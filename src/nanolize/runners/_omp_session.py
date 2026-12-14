# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For OMP only: what nanolize's three OMP adapters share (omp_author, omp_controller, omp_role).

An adapter runs headless OMP (``omp -p --mode json --no-tools``) for one call of nanolize's
harness and translates OMP's JSON event stream into what the harness reads. Nothing of one host or
one run is in this package: the model, optional provider and thinking level (``effort``), what a
session must not see and what it may read, where a call's record goes and each adapter's limits
come from one settings file (``load``). What makes an adapter one stays in the code: a headless
ephemeral session (``--no-session``), no extensions, MCP servers, LSP, memory, skills, rules,
context files (``AGENTS.md`` / ``CLAUDE.md``) or project-local approvals, a strict built-in tool
allowlist, and the sentences that tell the model how to hand in its answer.

The settings file is one JSON object; an unknown key is refused by name:

    {"model": "...",              null (Pi's configured default) unless written otherwise
     "provider": "...",           optional explicit Pi provider (passed as --provider; requires model)
     "effort": "off" ... "max",   Pi --thinking level (EFFORTS): EFFORT unless written otherwise;
                                  null: Pi's own default
     "sandbox": "bwrap" | "none", "bwrap" unless written otherwise
     "hide": [paths],             not visible in the sandbox, beside what every sandbox keeps back
     "expose": [paths],           mounted read-only
     "record_dir": path,          where each call's prompt, events and result go
     "path": [directories],       first on a session's PATH
     "author": {"effort", "sandbox", "path", "timeout", "attempts", "retry_pause", "tools", "prompt_prefix",
                "base_python", "dependencies", "forbidden_in_dependencies"},
     "controller": {"effort", "sandbox", "path", "timeout", "tools", "prompt_prefix"},
     "role": {"effort", "sandbox", "path", "tools"}}

Inside a ``bwrap`` sandbox, ``~/.omp`` (and ``PI_CODING_AGENT_DIR``) is hidden so a session cannot
read saved conversations, owner extensions, or the OS keyring. The adapter copies ``config.yml``
and ``models.yml`` into the session's ephemeral home directory (``home() / ".omp" / "agent"``),
moves credentials through OMP's own ``auth export`` → ``auth import -`` pipe with
``OMP_AUTH_ENCRYPT=false`` so the staged ``agent.db`` needs no keyring, and sets
``PI_CODING_AGENT_DIR`` and ``OMP_AUTH_ENCRYPT=false`` there. Where OMP differs from its Pi
ancestor: ``--no-tools`` keeps only the built-in tool allowlist (with ``--auto-approve`` and
``--no-rules``), a final ``agent_end`` omits ``willRetry`` with no trailing ``agent_settled``,
and bash exit codes arrive in ``result.details.exitCode``.
"""
from __future__ import annotations

import argparse
import contextlib
import errno
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path

from .. import confinement
from ..check_sandbox import DEVICES
from . import _claude_session as shared

CLI = "omp"
SANDBOX = shared.SANDBOX
REFUSED = shared.REFUSED
OFFLINE = shared.OFFLINE
STOPPED = shared.STOPPED
PRIVATE, PRIVATE_JSON, OUTSIDE = confinement.PRIVATE, confinement.PRIVATE_JSON, confinement.OUTSIDE
MODEL = None  # leave unset so Pi uses its configured default unless the settings name a model
PROVIDER = None
EFFORT = "high"
EFFORTS = ("off", "minimal", "low", "medium", "high", "xhigh", "max")
# Provider catalog and settings files copied into a sandboxed OMP session's ephemeral agent dir.
# Credentials travel through `omp auth export` | `omp auth import -`; saved sessions, caches and
# extensions are never copied.
AUTH_FILES = ("config.yml", "models.yml")
SETTINGS = {"model": MODEL, "provider": PROVIDER, "effort": EFFORT, "sandbox": SANDBOX,
            "hide": [], "expose": [], "record_dir": None, "path": []}
BLOCKS = {
    "author": {"effort": None, "sandbox": None, "path": [], "timeout": None, "attempts": 3, "retry_pause": 180,
               "tools": "bash,read,edit,write", "prompt_prefix": [], "base_python": None, "dependencies": None,
               "forbidden_in_dependencies": []},
    "controller": {"effort": None, "sandbox": None, "path": [], "timeout": None, "tools": "bash,read",
                   "prompt_prefix": []},
    "role": {"effort": None, "sandbox": None, "path": [], "tools": "bash,read,write"},
}
# Pi's built-in tool allowlist. None delegates to another agent or connects MCP servers.
TOOLS = ("read", "bash", "edit", "write", "grep", "find", "ls")
READING = {"read": ("path",), "grep": ("path",)}
_SAID = 500
_COUNTS = ("input", "cache_creation", "cache_read", "output")

Refused = shared.Refused
started_safely = shared.started_safely
private = shared.private
prefix = shared.prefix
home = shared.home
lodging = shared.lodging
discard = shared.discard
withheld = shared.withheld
apart = shared.apart
visible = shared.visible
unseen_interpreter = shared.unseen_interpreter
end_with_session = shared.end_with_session
add = shared.add
no_tokens = shared.no_tokens
usage = shared.usage
totals = shared.totals
say = shared.say
say_usage = shared.say_usage
say_opened = shared.say_opened
say_counted = shared.say_counted
refuse = shared.refuse
failed = shared.failed
write = shared.write
request = shared.request
limit = shared.limit
reserve = shared.reserve
within = shared.within
config = confinement.omp_config


def _tools(value, name):
    """A session's tool list: lowercase Pi built-in names from TOOLS separated by commas."""
    names = value.split(",") if isinstance(value, str) else []
    if not names or not all(tool in TOOLS for tool in names):
        raise Refused(name + " must be names separated by commas out of " + ", ".join(TOOLS)
                      + ": a session gets no other tool, so that it cannot delegate to another agent")
    return value


def _effort(value, name):
    """A session's thinking level: one of EFFORTS, or None for Pi's own default."""
    if value is not None and not (isinstance(value, str) and value in EFFORTS):
        raise Refused(name + " must be one of " + ", ".join(EFFORTS) + ", or null for the command line's own")
    return value


def _block(value, name):
    if not isinstance(value, dict):
        raise Refused(name + " must be an object")
    unknown = sorted(set(value) - set(BLOCKS[name]))
    if unknown:
        raise Refused("Unknown " + name + " settings: " + ", ".join(unknown))
    block = {**BLOCKS[name], **value}
    block["tools"] = _tools(block["tools"], name + ".tools")
    block["path"] = shared._paths(block["path"], name + ".path")
    if "sandbox" in value:
        shared._sandbox(block["sandbox"], name + ".sandbox")
    _effort(block["effort"], name + ".effort")
    if block.get("timeout") is not None:
        block["timeout"] = shared._number(block["timeout"], name + ".timeout", 1, 604800)
    if "prompt_prefix" in block:
        block["prompt_prefix"] = shared._paths(block["prompt_prefix"], name + ".prompt_prefix")
    if name == "author":
        if type(block["attempts"]) is not int or not 1 <= block["attempts"] <= 10:
            raise Refused("author.attempts must be an integer from 1 to 10")
        block["retry_pause"] = shared._number(block["retry_pause"], "author.retry_pause", 0, 86400)
        for key in ("base_python", "dependencies"):
            if block[key] is not None:
                block[key] = shared._path(block[key], "author." + key)
        if block["dependencies"] and not block["base_python"]:
            raise Refused("author.dependencies needs author.base_python: the dependencies are linked into "
                          "the environment the adapter makes from it")
        names = block["forbidden_in_dependencies"]
        if not isinstance(names, list) or not all(
                isinstance(item, str) and item and item not in {".", ".."} and "/" not in item and "\x00" not in item
                for item in names):
            raise Refused("author.forbidden_in_dependencies must be a list of file or directory names")
    return block


def load(path, adapter=None):
    """The settings of the three Pi adapters from the file at ``path``, checked and with defaults."""
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise Refused("Settings file not found: " + str(path)) from None
    except (OSError, ValueError):
        raise Refused("Settings file cannot be read as JSON: " + str(path)) from None
    if not isinstance(value, dict):
        raise Refused("Settings file must hold one JSON object")
    unknown = sorted(set(value) - set(SETTINGS) - set(BLOCKS))
    if unknown:
        raise Refused("Unknown settings: " + ", ".join(unknown))
    settings = {**SETTINGS, **{key: value[key] for key in SETTINGS if key in value}}
    for key in ("model", "provider"):
        item = settings[key]
        if item is not None and (not isinstance(item, str) or not item.strip() or len(item) > 200 or "\x00" in item):
            raise Refused(key + " must be a non-empty string, or null for the command line's own")
    if settings["provider"] and not settings["model"]:
        raise Refused("provider requires model in OMP settings (OMP accepts --provider only with --model)")
    _effort(settings["effort"], "effort")
    shared._sandbox(settings["sandbox"], "sandbox")
    for key in ("hide", "expose", "path"):
        settings[key] = shared._paths(settings[key], key)
    if settings["record_dir"] is not None:
        settings["record_dir"] = shared._path(settings["record_dir"], "record_dir")
    for name in BLOCKS:
        settings[name] = _block(value.get(name, {}), name)
    settings["hide"] += [item for item in confinement.private() if item not in settings["hide"]]
    if adapter is not None and settings[adapter]["sandbox"] is not None:
        settings["sandbox"] = settings[adapter]["sandbox"]
    if adapter is not None and "effort" in value.get(adapter, {}):
        settings["effort"] = settings[adapter]["effort"]
    return settings


def programs(settings):
    """Where the OMP command and the sandbox program are: {"omp": path, "bwrap": path}."""
    absolute = os.pathsep.join(entry for entry in os.environ.get("PATH", "").split(os.pathsep) if os.path.isabs(entry))
    found = {name: shutil.which(name, path=absolute) if absolute else None for name in (CLI, SANDBOX)}
    if found[CLI] is None:
        raise Refused("The " + CLI + " command (OMP coding agent) is not on PATH; this adapter runs OMP only")
    if settings["sandbox"] != "none" and found[SANDBOX] is None:
        raise Refused("The sandbox program " + SANDBOX + " (bubblewrap) is not on PATH. Install it, or write "
                      '"sandbox": "none" in the settings file to run sessions without a sandbox')
    if settings["sandbox"] == "none":
        print('nanolize OMP adapter: this session runs without a sandbox ("sandbox": "none" in its '
              "settings file)", file=sys.stderr, flush=True)
    return {name: os.path.abspath(path) if path else None for name, path in found.items()}


def _write_private(dst, data):
    fd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | os.O_NOFOLLOW, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    os.chmod(dst, 0o600)


def _stage_auth(cli=None):
    """Stage OMP provider config and credentials into the session's ephemeral home dir.

    On a host with an OS keyring, `agent.db` holds only ciphertext or no key at all, and the sandbox
    keeps the keyring out. Moving credentials through `omp auth export` → `omp auth import -` with
    `OMP_AUTH_ENCRYPT=false` writes a self-contained `agent.db` without putting plaintext JSON on
    disk. If `omp auth` is unavailable, fall back to copying `agent.db` as it is. Saved sessions,
    caches and owner extensions are never copied into the sandbox. ``cli`` is the OMP binary already
    validated by ``programs()`` (never a fresh unguarded PATH lookup)."""
    source_dir = config()
    target_dir = lodging() / ".omp" / "agent"
    target_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    (lodging() / ".omp" / "sessions").mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in AUTH_FILES:
        src = source_dir / name
        if not src.is_file():
            continue
        try:
            _write_private(target_dir / name, src.read_bytes())
        except OSError as error:
            raise Refused("A session's copy of OMP's " + name + " cannot be written ("
                          + type(error).__name__ + "); no session was started") from None
    if cli is None:
        absolute = os.pathsep.join(entry for entry in os.environ.get("PATH", "").split(os.pathsep)
                                   if os.path.isabs(entry))
        cli = shutil.which(CLI, path=absolute) if absolute else None
    exported = None
    if cli is not None and (source_dir / "agent.db").is_file():
        try:
            done = subprocess.run([cli, "auth", "export"], capture_output=True, timeout=60,
                                  stdin=subprocess.DEVNULL, cwd=str(lodging()))
            if done.returncode == 0 and done.stdout.strip():
                exported = done.stdout
        except (OSError, subprocess.TimeoutExpired):
            exported = None
    if exported is not None:
        try:
            clean_env = {name: value for name, value in os.environ.items()
                         if name not in (confinement.PRIVATE, confinement.PRIVATE_JSON)}
            imported = subprocess.run(
                [cli, "auth", "import", "-"], input=exported, capture_output=True, timeout=60,
                cwd=str(lodging()),
                env={**clean_env, "OMP_AUTH_ENCRYPT": "false", "PI_CODING_AGENT_DIR": str(target_dir)})
            if imported.returncode == 0 and (target_dir / "agent.db").is_file():
                os.chmod(target_dir / "agent.db", 0o600)
                return
        except (OSError, subprocess.TimeoutExpired):
            pass
    raw = source_dir / "agent.db"
    if raw.is_file():
        try:
            _write_private(target_dir / "agent.db", raw.read_bytes())
        except OSError as error:
            raise Refused("A session's copy of OMP's agent.db cannot be written ("
                          + type(error).__name__ + "); no session was started") from None


def environment(settings, adapter, workspace, first=()):
    """An OMP session's environment, isolated from owner agent directories when sandboxed."""
    entries = []
    for entry in (*settings[adapter]["path"], *settings["path"]):
        if not os.path.isdir(entry):
            raise Refused("path names a directory that does not exist: " + entry)
        if settings["sandbox"] != "none":
            places = [(confinement.real(entry), False), *((link, True) for link in shared._links(entry))]
            if not all(confinement.under(place, [confinement.real(workspace)]) is not None
                       or visible(place, settings, itself=itself)
                       for place, itself in places):
                raise Refused("path names " + entry + ", which a session will not find: it lies under /tmp or a "
                              "hidden path. Expose it (expose), or name a directory the session sees")
        if entry not in entries:
            entries.append(entry)
    entries = [*map(str, first), *entries]
    made = {name: value for name, value in os.environ.items() if name not in (PRIVATE, PRIVATE_JSON)}
    if entries:
        made["PATH"] = os.pathsep.join([*entries, *filter(None, [os.environ.get("PATH")])])
    made["PI_OFFLINE"] = "1"
    made["PI_TELEMETRY"] = "0"
    if settings["sandbox"] != "none":
        for name in OUTSIDE:
            made.pop(name, None)
        made.update(
            HOME=str(home()),
            PI_CODING_AGENT_DIR=str(home() / ".omp" / "agent"),
            PI_CODING_AGENT_SESSION_DIR=str(home() / ".omp" / "sessions"),
            OMP_AUTH_ENCRYPT="false",
        )
    return made


def sandbox(settings, workspace, found, *, writable=True, shown=(), handoff=None, covered=(), devices=False):
    """The bubblewrap command in front of an OMP session's own, or [] for sandbox "none"."""
    if settings["sandbox"] == "none":
        return []
    workspace = Path(workspace)
    unnamed = confinement.misnamed()
    if unnamed:
        held = ", ".join(json.dumps(item) for item in unnamed)[:_SAID]
        if confinement.taken() == PRIVATE_JSON:
            raise Refused(PRIVATE_JSON + " must be one JSON array of absolute paths and holds " + held + ": what it was "
                          "to name as private cannot be hidden from a session, so none is started. nanolize writes "
                          "this variable itself for the runners it starts: leave it unset, or write such an array")
        raise Refused("What the harness named as private (" + PRIVATE + ") holds " + held
                      + ", which is no absolute path: the path that was meant cannot be hidden from a session, so none "
                      "is started.")
    _real, _under, _outermost = confinement.real, confinement.under, confinement.outermost
    hidden = [_real(path) for path in settings["hide"]] + [_real(path) for path in covered]
    for path in _outermost(hidden):
        try:
            os.stat(path)
        except OSError as error:
            if error.errno not in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP):
                raise Refused("The hidden " + str(path) + " cannot be looked at (" + type(error).__name__ + "), so it "
                              "cannot be covered and a session might read it; no session is started. Make it "
                              "reachable for this account, or do not name it") from None
    own, place, temporary = _real(private()), home(), confinement.temporary()
    kept = [item for item in withheld() if item != own]
    if _under(own, temporary) is None:
        hidden.append(own)
    if settings["record_dir"]:
        os.makedirs(settings["record_dir"], mode=0o700, exist_ok=True)
        hidden.append(_real(settings["record_dir"]))
    exposed = []
    for path in settings["expose"]:
        if not os.path.exists(path):
            raise Refused("expose names a path that does not exist: " + path)
        for link in shared._links(path):
            others = [item for item in settings["expose"] if item != path]
            if not visible(link, {**settings, "hide": hidden, "expose": others}, itself=True):
                raise Refused("expose names " + path + " through the link " + str(link) + ", which a session will "
                              "not find (it lies under /tmp or a hidden path); name what it points to: " + str(_real(path)))
        exposed.append(_real(path))
    exposed += [_real(path) for path in shown]
    started = {Path(found[CLI]), _real(found[CLI])}
    for inside in dict.fromkeys([_real(config()), _real(Path.home() / ".omp")]):
        for program in sorted(started):
            if program != inside and program.is_relative_to(inside) and _under(program, exposed) is None:
                exposed.append(inside / program.relative_to(inside).parts[0])
    for path in (*exposed, workspace):
        for item in (*temporary, own):
            if item == path or item.is_relative_to(path):
                what = "The workspace " if path == workspace else "A session would get the exposed "
                raise Refused(what + str(path) + (" is or holds " if path == workspace else ", which is or holds ")
                              + str(item) + ", a temporary directory or the adapters' own: a session gets empty ones "
                              "of its own there. " + ("Work elsewhere" if path == workspace else "Expose less")
                              + ", or name another temporary directory (TMPDIR)")
    for path in exposed:
        for item in hidden:
            if item == path or item.is_relative_to(path):
                raise Refused("A session would see " + str(item) + ", which is hidden from it (hide, or the record "
                              "directory), through the exposed " + str(path) + "; expose less or hide the whole of it")
        for item in kept:
            if item != path and item.is_relative_to(path) and (item.exists() or item.is_symlink()):
                raise Refused("A session would see " + str(item) + ", which every sandbox keeps from its session (the "
                              "account's logins, keys and agents' sessions), through the exposed " + str(path)
                              + "; expose less, or expose " + str(item) + " itself when a session is to read it")
    for item in (*hidden, *(item for item in kept if item.exists() or item.is_symlink())):
        if item != workspace and item.is_relative_to(workspace):
            raise Refused("A session would see " + str(item) + ", which is hidden from it (hide, the record directory, "
                          "or what every sandbox keeps back), in its workspace " + str(workspace)
                          + "; it cannot lie inside a workspace")
    for program in sorted(started):
        if _under(program, hidden + kept) is not None and _under(program, exposed) is None:
            raise Refused("The " + CLI + " command (" + str(program) + ") lies under the hidden "
                          + str(_under(program, hidden + kept)) + ": no session could start it. Expose it or hide less")
    argv = [found[SANDBOX], "--ro-bind", "/", "/", "--dev", "/dev"]
    if devices:
        for device in sorted(path for pattern in DEVICES for path in glob.glob(pattern)):
            argv += ["--dev-bind", device, device]
    argv += [*confinement.PROCESSES[confinement.processes(found[SANDBOX])], "--unshare-ipc", "--tmpfs", "/tmp"]
    for path in temporary:
        if path != _real("/tmp") and path != Path(path.anchor) and path.is_dir():
            argv += ["--tmpfs", str(path)]
    covers = [path for path in _outermost(hidden + kept) if path.is_dir()]
    for path in _outermost(hidden + kept):
        if path in covers:
            argv += ["--tmpfs", str(path)]
        elif path.exists():
            argv += ["--ro-bind", os.devnull, str(path)]
    argv += ["--bind", str(lodging()), str(place)]
    for path in sorted(set(exposed), key=lambda item: (len(item.parts), str(item))):
        argv += ["--ro-bind", str(path), str(path)]
    around, kept_there = _real(Path.home()), place / ".omp"
    for path in sorted({_real(item) for item in settings["expose"]}, key=lambda item: (len(item.parts), str(item))):
        if path != around and path.is_relative_to(around):
            there = place / path.relative_to(around)
            if not there.is_relative_to(kept_there) and not kept_there.is_relative_to(there):
                argv += ["--ro-bind", str(path), str(there)]
    argv += ["--bind" if writable else "--ro-bind", str(workspace), str(workspace)]
    from .. import dependencies
    told = dependencies.told()
    if told:
        try:
            argv += dependencies.mounts(dependencies.lendable(workspace, told, hidden + kept), Path(lodging()) / "lent")
        except dependencies.Refused as error:
            raise Refused(error.strerror) from None
    if handoff is not None:
        argv += ["--bind", str(handoff), str(handoff)]
    theirs = {_real(workspace), place, *exposed, *([_real(handoff)] if handoff is not None else [])}
    for path in covers:
        if path not in theirs:
            argv += ["--remount-ro", str(path)]
    return argv + ["--chdir", str(workspace), "--die-with-parent"]


def command(settings, tools, found):
    """One headless OMP session with ``tools``: ephemeral, built-in allowlist only (no MCP/LSP/extensions)."""
    return ([found[CLI], "-p", "--mode", "json"]
            + (["--provider", settings["provider"]] if settings["provider"] else [])
            + (["--model", settings["model"]] if settings["model"] else [])
            + (["--thinking", settings["effort"]] if settings["effort"] else [])
            + ["--no-session", "--no-extensions", "--no-skills", "--no-rules",
               "--no-context-files", "--no-tools", "--auto-approve",
               "--offline", "--tools", tools])


def run(argv, workspace, text, log, seconds, *, grace=20, env=None, cli=None):
    """Stage OMP auth when sandboxed, then run through the shared socketpair + subreaper keeper."""
    if env is not None and env.get("PI_CODING_AGENT_DIR") == str(home() / ".omp" / "agent"):
        _stage_auth(cli=cli)
    return shared.run(argv, workspace, text, log, seconds, grace=grace, env=env)


def _count(value):
    return value if type(value) is int and value >= 0 else 0


def _message_text(content):
    if isinstance(content, str):
        return content
    parts = [part.get("text", "") for part in content or []
             if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)]
    return "\n".join(parts)


def _bash_exit_code(event):
    result = event.get("result") if isinstance(event.get("result"), dict) else {}
    details = result.get("details") if isinstance(result.get("details"), dict) else {}
    if type(details.get("exitCode")) is int:
        return details["exitCode"]
    structured = result.get("structuredContent") if isinstance(result.get("structuredContent"), dict) else {}
    code = structured.get("exit_code")
    if type(code) is int:
        return code
    if not event.get("isError") and not result.get("isError"):
        return 0
    text = shared._text(result.get("content"))
    found = re.search(r"(?:Command exited with code|Exit code)\s+(\d+)", text, re.IGNORECASE)
    return int(found.group(1)) if found and int(found.group(1)) else 1


def read(log, lent=()):
    """Parse OMP's ``--mode json`` event stream into the normalized adapter summary."""
    from . import named_references

    counts = no_tokens()
    model, plain, opened = None, None, set()
    asked, used, commands, calls = {}, {}, [], []
    shell = {}
    turns, cost_total, cost_seen = 0, 0.0, False
    seen_assistant, final_text, stop_reason, error_message = False, "", None, None
    settled, aborted = False, False

    for event in shared._events(log):
        if isinstance(event, str):
            plain = event or plain
            continue
        kind = event.get("type")
        if kind == "tool_execution_start":
            call_id = event.get("toolCallId")
            tool_name = event.get("toolName")
            args = event.get("args") if isinstance(event.get("args"), dict) else {}
            if lent and isinstance(tool_name, str):
                if tool_name == "bash":
                    named_references(args.get("command"), lent, opened, shell)
                for key in READING.get(tool_name, ()):
                    named_references(args.get(key), lent, opened, command=False)
            if isinstance(call_id, str) and call_id:
                if tool_name == "bash":
                    asked[call_id] = args.get("command")
                elif isinstance(tool_name, str) and tool_name:
                    used[call_id] = tool_name
        elif kind == "tool_execution_end":
            call_id = event.get("toolCallId")
            tool_name = event.get("toolName")
            if isinstance(call_id, str) and call_id in asked:
                run_command = asked.pop(call_id)
                if isinstance(run_command, str) and run_command:
                    commands.append({"type": "nanolize.command", "schema_version": 1, "command_id": call_id,
                                     "exit_code": _bash_exit_code(event), "command": run_command})
                    calls.append(commands[-1])
            elif isinstance(call_id, str) and call_id in used:
                name = used.pop(call_id)
                if isinstance(name, str) and name:
                    result = event.get("result") if isinstance(event.get("result"), dict) else {}
                    is_error = bool(event.get("isError") or result.get("isError"))
                    calls.append({"type": "nanolize.tool", "schema_version": 1, "tool": name, "ok": not is_error})
            elif isinstance(tool_name, str) and tool_name and tool_name != "bash":
                result = event.get("result") if isinstance(event.get("result"), dict) else {}
                is_error = bool(event.get("isError") or result.get("isError"))
                calls.append({"type": "nanolize.tool", "schema_version": 1, "tool": tool_name, "ok": not is_error})
        elif kind == "message_end":
            message = event.get("message")
            if not isinstance(message, dict) or message.get("role") != "assistant":
                continue
            seen_assistant = True
            turns += 1
            msg_model = message.get("model")
            msg_provider = message.get("provider")
            if isinstance(msg_model, str) and msg_model:
                model = (msg_provider + "/" + msg_model
                         if isinstance(msg_provider, str) and msg_provider and "/" not in msg_model else msg_model)
            msg_usage = message.get("usage")
            if isinstance(msg_usage, dict):
                inp = _count(msg_usage.get("input"))
                out = _count(msg_usage.get("output"))
                cache_read = _count(msg_usage.get("cacheRead"))
                cache_write = _count(msg_usage.get("cacheWrite"))
                reasoning = _count(msg_usage.get("reasoning"))
                total_tokens = _count(msg_usage.get("totalTokens"))
                if reasoning and total_tokens >= inp + out + cache_read + cache_write + reasoning:
                    out += reasoning
                counts["input"] += inp
                counts["output"] += out
                counts["cache_read"] += cache_read
                counts["cache_creation"] += cache_write
                cost = msg_usage.get("cost")
                if isinstance(cost, dict):
                    total_cost = cost.get("total")
                    if type(total_cost) in (int, float) and math.isfinite(total_cost) and total_cost >= 0:
                        cost_total += float(total_cost)
                        cost_seen = True
            msg_stop = message.get("stopReason")
            if isinstance(msg_stop, str) and msg_stop:
                stop_reason = msg_stop
            msg_err = message.get("errorMessage")
            if isinstance(msg_err, str) and msg_err.strip():
                error_message = msg_err.strip()
            elif stop_reason not in ("error", "aborted"):
                # A later assistant turn succeeded (for example after Pi's built-in auto_retry):
                # clear any transient errorMessage from an earlier retried turn.
                error_message = None
            text = _message_text(message.get("content"))
            if text:
                final_text = text
        elif kind == "auto_retry_end":
            if event.get("success") is True and stop_reason not in ("error", "aborted"):
                error_message = None
        elif kind == "agent_end":
            # OMP omits willRetry on the final agent_end and emits no agent_settled;
            # only an explicit willRetry=True still has another attempt coming.
            if event.get("aborted") is True:
                aborted = True
            if event.get("willRetry") is not True:
                settled = True
        elif kind == "agent_settled":
            settled = True
            if event.get("aborted") is True:
                aborted = True

    from_result = settled and seen_assistant
    is_error = (not from_result or aborted or stop_reason in ("error", "aborted") or bool(error_message))
    result = None
    if from_result:
        result = {
            "subtype": "error" if is_error else "success",
            "is_error": is_error,
            "result": error_message if (is_error and error_message) else final_text,
            "num_turns": turns,
            "total_cost_usd": cost_total if cost_seen else None,
        }
    said = error_message if error_message else (plain if not from_result else None)
    return {
        "result": result,
        "counts": counts,
        "from_result": from_result,
        "model": model,
        "thought": 0,
        "opened": opened,
        "commands": commands,
        "calls": calls,
        "said": " ".join(said.split())[:_SAID] if said else None,
    }


def finished(code, result):
    """Whether an OMP session ended cleanly with a non-error final assistant result."""
    return code == 0 and bool(result) and result.get("subtype") == "success" and not result.get("is_error")


def answering(argv, prog, description, adapter, call):
    parser = argparse.ArgumentParser(prog=prog, description=description)
    parser.add_argument("--settings", required=True, help="the adapters' settings file (JSON)")
    parser.add_argument("result_path", help="where the answer is saved")
    parser.add_argument("schema_path", help="the JSON schema of the answer")
    options = parser.parse_args(argv)
    try:
        started_safely()
        return call(load(options.settings, adapter), Path(os.path.abspath(options.result_path)), Path(options.schema_path))
    except Refused as error:
        return refuse(error)


@contextlib.contextmanager
def record(settings, beside=None):
    if settings["record_dir"]:
        directory = Path(settings["record_dir"]) / uuid.uuid4().hex
        directory.mkdir(mode=0o700, parents=True)
        yield directory
    elif beside is not None:
        directory = Path(beside) / "omp-session"
        directory.mkdir(mode=0o700, exist_ok=True)
        yield directory
    else:
        with tempfile.TemporaryDirectory(prefix="record-", dir=private()) as name:
            yield Path(name)


def describe(directory, settings, **fields):
    write(Path(directory) / "metadata.json", json.dumps({
        "cli": CLI, "provider": settings["provider"], "model": settings["model"],
        "effort": settings["effort"], "sandbox": settings["sandbox"],
        "started": time.time(), **fields}))
