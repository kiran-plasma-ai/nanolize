# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reusable installation evidence and version-bound review delivery.

Installation executes only caller-supplied commands. Report generation defaults to
repairing completed regressions using the existing frozen contract; callers may
explicitly disable repair. No adapter replaces baselines or publishes source.
"""
from __future__ import annotations

import copy
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from .capabilities import candidate_use, source_inventory
from .records import MAX_COMPARISON_BYTES, digest, file_sha256, read_json
from .repository import (SELECTABLE, blocking, collect_snapshot, git_source, git_worktree,
                         is_private_state, run_git)
from . import verification as checks_api

SYSTEM_ENVIRONMENT = [
    "PATH", "HOME", "USERPROFILE", "SystemRoot", "WINDIR", "COMSPEC", "PATHEXT",
    "TEMP", "TMP", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "SSL_CERT_FILE",
    "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "http_proxy", "https_proxy", "no_proxy",
]


def _read_record(path):
    """A saved record of evidence (a comparison, an installation), read with the bound a comparison has:
    a job saves its comparisons within that one and reads them with it (records.MAX_COMPARISON_BYTES), and
    a report or a repair made by hand of a job's record must read what the job delivered from."""
    return read_json(Path(path).expanduser().absolute(), limit=MAX_COMPARISON_BYTES)


def _output_path(value):
    if value is None:
        return None
    path = Path(value).expanduser().absolute()
    if path.suffix.lower() != ".json":
        raise ValueError("Evidence output must use a .json extension")
    if path.exists() or path.is_symlink():
        raise ValueError("Evidence output already exists; choose a new path")
    return path


# Never build inputs: per-run caches, plus local environments when no Git ignore rules apply.
COPY_CACHES = {"__pycache__", ".pytest_cache"}
COPY_ENVIRONMENTS = {".git", ".venv", "venv", ".tox", ".nox", ".mypy_cache", ".ruff_cache"}


def _git_quiet(root, *argv):
    try:
        return run_git(Path(root), *argv, timeout=300)
    except (OSError, subprocess.SubprocessError):
        return None


def _git_head(root):
    result = _git_quiet(root, "rev-parse", "--verify", "-q", "HEAD")
    return result.stdout.decode().strip() if result is not None and result.returncode == 0 else None


def _build_inputs(root):
    """Paths a build may read: tracked and unignored files, the set a job binds as its candidate."""
    listed = _git_quiet(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard")
    names, skip = set(), set(COPY_CACHES)
    if listed is not None and listed.returncode == 0:
        names = {os.fsdecode(name) for name in listed.stdout.split(b"\0") if name}
    else:
        skip |= COPY_ENVIRONMENTS
        for directory, dirs, files in os.walk(root, followlinks=False):
            linked = [name for name in dirs if Path(directory, name).is_symlink()]
            dirs[:] = sorted(name for name in dirs if name not in linked and name not in skip
                             and not is_private_state(name))
            names.update(Path(directory, name).relative_to(root).as_posix() for name in files + linked)
    return sorted(name for name in names
                  if not any(part in skip or is_private_state(part) for part in Path(name).parts))


def _file_binding(path):
    if path.is_symlink():
        return "symlink:" + os.readlink(path)
    if not path.is_file():
        return None
    return file_sha256(path)


def _installation_copy(root, scratch):
    """Copy the checkout's build inputs into scratch, so building never writes into it.

    A Git checkout's copy shares its object store read-only and sits at the same commit,
    so tools that read Git metadata, such as setuptools-scm, see the same revision and
    dirty state. Returns the copy, a binding of every copied file and the copy's HEAD.
    """
    destination = scratch / "source" / root.name
    destination.parent.mkdir()
    head, git_metadata = _git_head(root), False
    # Cloned from the checkout's Git directory where a repository outside it names that (a job's
    # worktree): what the checkout itself says of its repository is the candidate's to write.
    source = head and git_source(root)
    if source:
        git_metadata = True
        for directory, argv in (
                # References as files, whatever the account's settings say: the copy's HEAD is read as a file
                # once a step ran (_copy_head), and another storage would keep it elsewhere.
                (destination.parent, ("-c", "init.defaultRefFormat=files", "clone", "--quiet", "--shared",
                                      "--no-checkout", str(source), str(destination))),
                (destination, ("update-ref", "--no-deref", "HEAD", head)),
                (destination, ("reset", "--quiet"))):  # index at HEAD; the files are copied below
            result = _git_quiet(directory, *argv)
            if result is None or result.returncode:
                git_metadata = False
                shutil.rmtree(destination, ignore_errors=True)
                break
    destination.mkdir(exist_ok=True)
    entries, hollow = [], []
    for name in _build_inputs(root):
        source = root / name
        if source.is_dir() and not source.is_symlink():  # a submodule or nested repository
            if not any(source.iterdir()):
                hollow.append(name)  # one that was not fetched: the empty directory a checkout has for it
            for directory, dirs, files in os.walk(source, followlinks=False):
                linked = [item for item in dirs if Path(directory, item).is_symlink()]
                dirs[:] = sorted(item for item in dirs if item != ".git" and item not in linked)
                entries += [Path(directory, item).relative_to(root).as_posix()
                            for item in files + linked if item != ".git"]
        elif source.is_symlink() or source.is_file():
            entries.append(name)
    for name in entries:
        source, target = root / name, destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_symlink():
            os.symlink(os.readlink(source), target)
        else:
            shutil.copy2(source, target)
    for name in hollow:  # without it the copy's Git would call the entry deleted
        (destination / name).mkdir(parents=True, exist_ok=True)
    binding = {name: _file_binding(destination / name) for name in entries}
    return destination, binding, head if git_metadata else None


def _copy_head(copy_root):
    """What the build copy's repository says it is at: the bytes of its ``HEAD`` file, read as a
    file, or None when that is no plain file. The copy's repository lies in the copy, where the
    installation steps write, so once a step ran nanolize does not run Git there (repository.run_git
    says why): the copy was left at a commit by its id, and a step that moves it rewrites this file."""
    path = Path(copy_root) / ".git" / "HEAD"
    try:
        if (Path(copy_root) / ".git").is_symlink() or path.is_symlink() or not path.is_file():
            return None
        with path.open("rb") as stream:
            return stream.read(4096)
    except OSError:
        return None


def _shared_objects(copy_root):
    """The object stores a build copy borrows from (its alternates), as Git wrote them when the copy
    was made, before any check ran: what a check in a sandbox has to see to read the copy's
    revision and history (check_sandbox). Empty for a copy that is no Git checkout."""
    try:
        lines = (Path(copy_root) / ".git/objects/info/alternates").read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeError):
        return []
    return [line for line in lines if os.path.isabs(line) and Path(line).is_dir()]


NO_PLAN = "plan must be a capability plan (plan_capabilities)"  # what is given as one and is none


def capability_plan(plan):
    """``plan`` as the caller of a tool or a command gave it for an installation check: refused
    where it is given and is no capability plan. check_installation reads a plan for the inventory
    alone and reads anything else as none (a job hands it what its record holds), so what a person
    gave by mistake would be passed over in silence."""
    if plan is not None and not (isinstance(plan, dict) and plan.get("operation") == "capability_plan"):
        raise ValueError(NO_PLAN)
    return plan


# Why a finding makes the inventory of a checkout incomplete, by the word capabilities.candidate_use has for it
# and two of this module's own (no plan was given; the finding stops every reader): what the record of an
# installation check says (``inventory_incomplete``), so that a check whose steps passed does not fail without a word.
INCOMPLETE = {
    "no_plan": "No plan was given, so every finding that makes the snapshot incomplete counts: a Python file that "
               "may be production source and does not parse, a link that leads nowhere. With the plan of the "
               "candidate's original (plan or plan_path of the tool, --plan of the command) such a file is set aside "
               "where the original has the same finding, the plan's selection does not use the file and the "
               "candidate left it as the plan recorded it.",
    "every_reader": "The finding stops every reader, whatever a plan selects: its message says what was found.",
    "added": "The plan holds no such finding about the file: the candidate made it.",
    "changed": "The file is not as the plan recorded it of the original: the candidate changed it.",
    "used": "The plan's selection uses the file.",
    "link_text": "The link's text is absolute, leads out of the repository or passes another link (a link to itself "
                 "does). No fingerprint is taken of such a link, so a tree that holds it is never set aside for it. "
                 "Removing the link from the candidate's commit clears it there; a job's candidates hold no link "
                 "their selection does not use, except one at a name the verifier keeps in every candidate (the "
                 "doctor blocks for that one). Or, in the original, remove the link or give it a relative text that "
                 "stays inside the repository and passes no other link, and plan again.",
    "earlier_plan": "The plan does not say what was read of the file: it was made before plans recorded that. Make "
                    "the plan again.",
}


def _identity(root, plan=None, stopped=None):
    """What saved evidence is bound to of the tree at ``root``: its repository, its source, its
    source, test and dependency files, its commit, and whether its snapshot is ``complete``.

    Complete is asked for a candidate, whose original was frozen with whatever it could not read
    or parse of the files its selection does not use. With the original's ``plan`` (a capability
    plan) a finding about such a file does not make the candidate incomplete where it is the
    original's own, unchanged (capabilities.candidate_use): the comparison of the candidate was
    judged the same way. Without a plan there is nothing to hold a finding to: the snapshot's own
    ``complete`` decides, as it always did. ``stopped``: a list that is given each finding that
    makes the inventory incomplete, with its code, path and message and ``why`` it does (a key of
    INCOMPLETE)."""
    snapshot = collect_snapshot(root)
    planned = not snapshot["complete"] and isinstance(plan, dict) and plan.get("operation") == "capability_plan"
    try:  # all that reads the plan: one that is no plan breaks where its selection is asked, not only where it is made
        why = candidate_use(plan) if planned else None
        left = [{"code": finding.get("code"), "path": finding.get("path"), "message": finding.get("message"),
                 "why": reason} for finding in blocking(snapshot)
                for reason in ["every_reader" if finding.get("code") not in SELECTABLE
                               else why(finding) if why else "no_plan"] if reason is not None]
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError(NO_PLAN) from error
    if stopped is not None:
        stopped.extend(left)
    complete = not left
    return {
        "repository_id": snapshot["repository_id"],
        "candidate_source_sha256": digest(source_inventory(root)),
        "candidate_contract_sha256": digest({
            name: entry["sha256"] for name, entry in snapshot["files"].items()
            if entry.get("kind") in {"source", "test", "dependency"}
        }),
        "complete": complete,
        "git_head": snapshot["git_head"],
    }


def bound_identity(root, report, *, require_inputs=False):
    """The current candidate identity, after checking a saved verification is bound to it.

    Repository, source, contract and revision bindings must match the current
    candidate and its frozen verification inputs must be unchanged.
    ``require_inputs`` also rejects a report without input bindings.
    """
    identity = _identity(root, report.get("plan"))  # complete as the saved comparison judged it, by its plan
    if not identity["complete"]:
        raise ValueError("Cannot bind saved verification to an incomplete current source inventory")
    for key in ("repository_id", "candidate_source_sha256", "candidate_contract_sha256"):
        if report.get(key) != identity[key]:
            raise ValueError("Saved verification binding is missing or belongs to changed candidate code: " + key)
    if report.get("candidate_git_head") != identity["git_head"]:
        raise ValueError("Verification belongs to a different candidate Git revision")
    # Explicit data assets/scripts are also bound, including inputs outside the
    # ordinary source/test/dependency classifications.
    inputs = report.get("verification_inputs")
    if inputs is None:
        if require_inputs:
            raise ValueError("Repair requires frozen verification input bindings")
    elif digest(checks_api._refresh_inputs(root, inputs)) != report.get("current_verification_inputs_sha256"):
        raise ValueError("Frozen verification inputs changed after the saved verification")
    return identity


def _expand(value, replacements):
    if isinstance(value, str):
        for key, replacement in replacements.items():
            value = value.replace("{" + key + "}", replacement)
        return value
    if isinstance(value, list):
        return [_expand(item, replacements) for item in value]
    if isinstance(value, dict):
        return {key: _expand(item, replacements) for key, item in value.items()}
    return value


def _site_directories(environment):
    """Where a fresh environment installs packages: its site-packages directories."""
    return sorted(str(path) for pattern in ("lib*/python*/site-packages", "Lib/site-packages")
                  for path in Path(environment).glob(pattern) if path.is_dir())


TIME_LIMIT = "time_limit_ended"  # the reason of a step that a caller's ``limit`` ended, or kept from starting
# What an installation step starts with: the fresh venv's interpreter, a Node and its npm, or Cargo.
INSTALLATION_PROGRAMS = ("{python}", "{node}", "{npm}", "{cargo}")
NODE_PROGRAMS = {"{node}": "node", "{npm}": "npm"}
CARGO_PROGRAMS = {"{cargo}": "cargo"}
NO_PYTHON_STEP = "no_python_step"  # why no venv was made: no step starts with {python}
PROGRAM_NOT_FOUND = "program_not_found"  # the reason of a step whose program is not on its PATH


def require_installation_programs(checks):
    """Refuse a list of installation steps of which one starts with anything but a program an
    installation runs (INSTALLATION_PROGRAMS)."""
    if any(check["argv"][0] not in INSTALLATION_PROGRAMS for check in checks):
        raise ValueError("Installation checks must start with {python}, the fresh interpreter, or with {node} or "
                         "{npm}, the Node on the step's PATH and its npm, or with {cargo}, the Cargo on its PATH")


def _program_version(program, env):
    """What a program answers to --version, as the record of a runtime: recorded, or why not."""
    try:
        answer = subprocess.run([program, "--version"], env=env, stdin=subprocess.DEVNULL, capture_output=True,
                                text=True, timeout=60)
    except (OSError, subprocess.SubprocessError) as error:
        return {"status": "unavailable", "error": type(error).__name__}
    if answer.returncode or not answer.stdout.strip():
        return {"status": "unavailable", "exit_code": answer.returncode}
    return {"status": "recorded", "version": answer.stdout.strip()[:40]}


def _within(scratch, check, deadline):
    """The result of ``check``, run in ``scratch`` for no longer than until ``deadline`` (of
    time.monotonic; None: for its own timeout, as always). A check that the deadline ended and
    not its own timeout, or that had less than a second before it, says so (``reason``
    TIME_LIMIT, the status ``timed_out`` or ``not_run``): nothing was learned of it."""
    left = None if deadline is None else int(deadline - time.monotonic())
    if left is None or left >= check["timeout"]:
        return checks_api._run_check(scratch, check)
    if left < 1:
        return {"name": check["name"], "status": "not_run", "exit_code": None, "reason": TIME_LIMIT}
    result = checks_api._run_check(scratch, {**check, "timeout": left})
    return {**result, "reason": TIME_LIMIT} if result["status"] == "timed_out" else result


def check_installation(path, checks, output=None, python_executable=None, allow_execution=False, *, manifest=None,
                       plan=None, limit=None):
    """Create a fresh venv and run explicit build/install/smoke checks.

    Commands must start with {python}, the fresh venv's interpreter, with {node} or {npm}: the
    Node that is first on the step's PATH (its own ``env``'s, else the inherited one) and the npm
    beside it on that PATH, or with {cargo}: the Cargo first on that PATH. A list without a
    {python} step makes no venv: {environment} is then an empty directory for what the steps
    install, and what stands for Python's runtime metadata is what the Node/npm or Cargo answer
    to --version before and after the steps (``node_runtimes`` / ``cargo_runtimes``). A step whose
    program is not found fails with the reason PROGRAM_NOT_FOUND. npm's cache and Cargo's target
    directory (``CARGO_TARGET_DIR`` = ``{environment}/cargo-target``) live in the scratch, so a
    build writes nothing into the copy or the home directory. Steps run outside the copy, so a
    Cargo step names the manifest (``--manifest-path {repo}/Cargo.toml``). Cargo's own ``CARGO_HOME`` and
    ``RUSTUP_HOME`` pass through from the step's ``env`` or the inherited environment (and a
    ``RUSTUP_HOME`` is mounted read-only into a confined step).

    {repo} and {environment} are literal
    placeholders. {repo} is a private copy of the checkout's tracked and unignored files
    (a Git checkout keeps its revision and history read-only), so build output never
    lands in the checkout; changing a copied file or the copy's HEAD fails the check.
    The working directory is outside the checkout. No install command, package manager,
    or smoke check is guessed. Where checks run confined (check_sandbox), these do too, in
    the scratch directory that holds the copy and the environment, and keep the network
    unless a check says ``"network": false``: an installation fetches what the build requires.

    A step the job's owner excluded because it cannot be executed here (it needs a GPU,
    check_executor.EXCLUDED) does not run: it neither passes nor fails nor ends the steps after it.
    An installation that nothing else kept from passing then has the status ``not_run``: a gap
    (acceptance's installation_not_passed, with the reason) and never a failure to repair, as the
    owner's delivery checks so excluded are.

    ``manifest`` (a job's, or the one a caller checks an installation for): its asset and cache
    directories are each step's too where the step names none (capability_verification.with_directories),
    as they are its behavior checks'. The record's ``checks`` stay the declared ones.

    ``plan``: the capability plan of the original this checkout is a candidate of (or is). It is
    read for one thing, whether the checkout's inventory is complete (_identity): an installation
    whose steps pass has failed where it is not, and with the plan what the original itself could
    not read or parse of the files its selection does not use, left as it was, is no reason for
    that (capabilities.candidate_use: not a file the candidate changed or added, not a link of
    which no fingerprint is recorded, nothing under a plan made before fingerprints were recorded).
    Without it every such file is one. Where the inventory is incomplete the record says for which
    files and why (``inventory_incomplete``: the first findings, their number, and a sentence for
    each reason among them, INCOMPLETE), so that steps which all passed do not fail without a word.
    What is no capability plan is read as none (capability_plan refuses one for a caller by hand).

    ``limit``: the seconds the environment's creation and the steps may take in all, for a caller
    that has only so long (a trial before a job, check_trial.run). Each then runs for what is
    left of them where that is less than its own timeout, and one that they ended or kept from
    starting says so (_within): no failure of the installation, and the steps after it did not
    run either.
    """
    from .check_executor import EXCLUDED
    checks_api._require_execution(allow_execution)
    declared = checks_api._checks(checks)
    require_installation_programs(declared)
    uses_python = any(check["argv"][0] == "{python}" for check in declared)
    root = Path(path).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Installation target must be a repository directory")
    destination = _output_path(output)
    held = []  # what makes the checkout's inventory incomplete, where it is (the record's inventory_incomplete)
    before = _identity(root, plan, held)
    interpreter = python_executable or sys.executable
    if not isinstance(interpreter, str) or not interpreter or "\x00" in interpreter:
        raise ValueError("python_executable must identify an explicit interpreter")
    with tempfile.TemporaryDirectory(prefix="nanolize-install-") as directory:
        scratch = Path(directory)
        checkout = git_worktree(root)
        copy_root, copy_binding, copy_head = _installation_copy(checkout, scratch)
        project = root.relative_to(checkout)
        copy_project = copy_root / project
        project_binding = {Path(name).relative_to(project).as_posix(): value
                           for name, value in copy_binding.items() if Path(name).is_relative_to(project)}
        copy_at = _copy_head(copy_root) if copy_head else None  # before any step runs
        environment = scratch / "environment"
        executable = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")
        creation = checks_api._checks([{
            "name": "create-isolated-environment",
            "argv": [interpreter, "-I", "-m", "venv", str(environment)],
            "timeout": 300,
            "env_allowlist": SYSTEM_ENVIRONMENT,
        }])[0]
        deadline = None if limit is None else time.monotonic() + limit
        if uses_python:
            created = _within(scratch, creation, deadline)
        else:  # no step runs Python: an empty place for what the steps install, and no venv
            environment.mkdir()
            created = {"name": creation["name"], "status": "not_run", "exit_code": None, "reason": NO_PYTHON_STEP}
        results = []
        initial_environment = final_environment = None
        node_programs, node_before, node_after, missing = {}, {}, {}, set()
        cargo_programs, cargo_before, cargo_after = {}, {}, {}
        if (created["status"] == "passed" and executable.is_file()) if uses_python else True:
            replacements = {"repo": str(copy_project), "environment": str(environment),
                            **({"python": str(executable)} if uses_python else {})}
            expanded = []
            for declaration in declared:
                check, own, added = copy.deepcopy(declaration), dict(replacements), {}
                if uses_python:
                    added = {"PYTHONNOUSERSITE": "1", "VIRTUAL_ENV": str(environment),
                             "PATH": str(executable.parent) + os.pathsep + os.environ.get("PATH", "")}
                if declaration["argv"][0] in NODE_PROGRAMS:
                    # The Node of the step's own PATH, else of the inherited one, and the npm found the same way.
                    search = check.get("env", {}).get("PATH") or os.environ.get("PATH", "")
                    found = {name: shutil.which(name, path=search) for name in NODE_PROGRAMS.values()}
                    wanted = NODE_PROGRAMS[declaration["argv"][0]]
                    if found[wanted] is None or found["node"] is None:
                        missing.add(declaration["name"])
                    else:
                        own.update({name: os.path.abspath(path) for name, path in found.items() if path})
                        # Each program with the PATH of the step that runs it: its version is asked with that one.
                        node_programs.update({own[name]: search for name in found if name in own})
                        # npm starts the Node it finds first on PATH, which is the one found here by the same search.
                        added = {**added, "npm_config_cache": str(scratch / "npm-cache"),
                                 "npm_config_update_notifier": "false"}
                if declaration["argv"][0] in CARGO_PROGRAMS:
                    search = check.get("env", {}).get("PATH") or os.environ.get("PATH", "")
                    cargo = shutil.which("cargo", path=search)
                    if cargo is None:
                        missing.add(declaration["name"])
                    else:
                        own["cargo"] = os.path.abspath(cargo)
                        stated = check.get("env", {})
                        host_cargo_home = Path(stated.get("CARGO_HOME") or os.environ.get("CARGO_HOME")
                                               or (Path.home() / ".cargo"))
                        added = {**added, "CARGO_TARGET_DIR": str(environment / "cargo-target"),
                                 "CARGO_HOME": str(environment / "cargo-home")}
                        step_cargo_env = {}
                        for name in ("RUSTUP_HOME", "RUSTUP_TOOLCHAIN"):
                            value = stated.get(name) or os.environ.get(name)
                            if value:
                                added[name] = value
                                step_cargo_env[name] = value
                        cargo_programs[(os.path.abspath(cargo), search)] = step_cargo_env
                        if stated.get("CARGO_HOME") and check.get("sandbox") == "none":
                            added["CARGO_HOME"] = stated["CARGO_HOME"]
                        for cache_home in (host_cargo_home, Path(added["RUSTUP_HOME"]) if added.get("RUSTUP_HOME") else None):
                            if cache_home is not None and cache_home.is_dir():
                                check["assets"] = list(dict.fromkeys([*(check.get("assets") or []), str(cache_home)]))
                check = _expand(check, own)
                check.setdefault("env_allowlist", list(SYSTEM_ENVIRONMENT))
                # An installation step fetches what the build requires: it keeps the network where it runs
                # confined (check_sandbox) unless it says otherwise. The rest of the sandbox holds for it.
                check.setdefault("network", True)
                if declaration["argv"][0] in CARGO_PROGRAMS and added.get("CARGO_HOME") == str(environment / "cargo-home"):
                    # Scratch CARGO_HOME: Cargo's lock and global-cache database stay writable here;
                    # cached .crate files/index/git are borrowed from the host's CARGO_HOME.
                    from .verification import _prepare_cargo_home
                    scratch_home = Path(added["CARGO_HOME"])
                    online = bool(check["network"]) and check.get("sandbox") != "none"
                    _prepare_cargo_home(scratch_home, host_cargo_home, writable_cache=online)
                    if online:
                        shared = [host_cargo_home / "registry" / "cache", host_cargo_home / "git" / "db"]
                        check["_writable"] = list(dict.fromkeys([
                            *(check.get("_writable") or []), *(str(p) for p in shared if p.is_dir())]))
                if added or "env" in check:
                    check["env"] = {**added, **check.get("env", {})}
                from .capability_verification import with_directories
                expanded.append(with_directories(manifest, check))
            probe = {key: value for key, value in os.environ.items() if key in SYSTEM_ENVIRONMENT}

            def versions():
                # npm is a program of Node's: it finds its Node on PATH, and a host that prepared a Node
                # environment gives that PATH to the step alone. Asked with the server's PATH, npm found no
                # Node there (or another one) and an installation whose steps had passed did not pass.
                return {program: _program_version(program, {**probe, "PATH": os.path.dirname(program) + os.pathsep + search})
                        for program, search in sorted(node_programs.items())}

            def cargo_versions():
                return {program: _program_version(
                    program, {**probe, **step_env,
                              "PATH": os.path.dirname(program) + os.pathsep + search})
                    for (program, search), step_env in sorted(cargo_programs.items())}
            node_before = versions()
            cargo_before = cargo_versions()
            # The copy shares the checkout's object store: a check in a sandbox reads of it what a check may
            # read of a repository (check_sandbox, git_view), wherever it lies.
            shared = (str(copy_root), _shared_objects(copy_root), copy_head)
            expanded = [{**check, "_borrowed": shared} for check in checks_api._checks(expanded)]
            initial_environment = checks_api._environment(scratch, expanded)
            began = time.time()  # before any check: what one step makes is no file of the candidate to the next
            for position, check in enumerate(expanded):
                if check["name"] in missing:
                    # Nothing to start: the step fails for that, and the steps after it did not run.
                    result = {"name": check["name"], "status": "failed", "exit_code": None, "reason": PROGRAM_NOT_FOUND}
                else:
                    result = _within(scratch, check, deadline)
                results.append(result)
                if result.get("reason") == EXCLUDED:
                    continue  # its owner excluded it: it did not run, and the steps after it do
                if result["status"] != "passed":
                    # What the output says went wrong, read while the copy and the environment exist
                    # (failure_digest): a frame of the copy, or of a file installed from it, is the
                    # candidate's own file and line. The copy's files are the ones it was made of, with
                    # the bytes they had then (copy_binding): the checks run the candidate's code with the
                    # copy and its index in reach, so neither what is there now nor what is staged now
                    # says what the candidate is.
                    from . import failure_digest
                    from .repair_policy import _text
                    errors = [error for error in failure_digest.from_output(
                        _text(result), copy_project, began, installed=_site_directories(environment),
                        tracked=project_binding) if error]
                    result.pop("output_errors", None)
                    if errors:
                        result["output_errors"] = errors
                    # A step that builds, and a transform that refused a file of the copy: which file, where,
                    # and what the transform says (case_reports.asked_transform), read while the copy exists.
                    from .case_reports import asked_transform
                    refused = asked_transform(_text(result), copy_project, began, tracked=project_binding, output=True)
                    result.pop("output_transform", None)
                    if refused:
                        result["output_transform"] = refused
                    for remainder in expanded[position + 1:]:
                        results.append({"name": remainder["name"], "status": "not_run",
                                        "exit_code": None, "reason": "previous_installation_step_failed"})
                    break
            final_environment = checks_api._environment(scratch, expanded)
            node_after = versions()
            cargo_after = cargo_versions()
        after = _identity(root, plan, held if before["complete"] else None)
        copy_unchanged = ({name: _file_binding(copy_root / name) for name in copy_binding} == copy_binding
                          and (copy_head is None or _copy_head(copy_root) == copy_at))
        unchanged = copy_unchanged and all(before[key] == after[key] for key in (
            "repository_id", "candidate_source_sha256", "candidate_contract_sha256", "git_head"))
        excluded = sum(result.get("reason") == EXCLUDED for result in results)
        passed = bool(results) and all(result["status"] == "passed" or result.get("reason") == EXCLUDED
                                       for result in results)
        metadata_complete = all(
            isinstance(observation, dict)
            and bool(observation.get("python_runtimes"))
            and all(runtime.get("status") == "recorded"
                    for runtime in observation["python_runtimes"].values())
            for observation in (initial_environment, final_environment)
        ) if uses_python else True
        uses_node = any(check["argv"][0] in NODE_PROGRAMS for check in declared)
        if uses_node:
            # What stands for Python's runtime metadata: the Node and the npm the steps ran, asked their
            # version before and after, and the same both times.
            metadata_complete = (metadata_complete and bool(node_before) and node_before == node_after
                                 and all(runtime["status"] == "recorded" for runtime in node_before.values()))
        uses_cargo = any(check["argv"][0] in CARGO_PROGRAMS for check in declared)
        if uses_cargo:
            metadata_complete = (metadata_complete and bool(cargo_before) and cargo_before == cargo_after
                                 and all(runtime["status"] == "recorded" for runtime in cargo_before.values()))
        sound = passed and unchanged and metadata_complete and before["complete"] and after["complete"]
        status = "failed" if not sound else "not_run" if excluded else "passed"
        report = {
            "schema_version": 1, "operation": "installation_check", "status": status,
            **before, "source_and_contract_unchanged": unchanged,
            **({"inventory_incomplete": {
                "findings": held[:5], "total": len(held),
                "reasons": {word: INCOMPLETE[word] for word in dict.fromkeys(item["why"] for item in held)}}}
               if held else {}),
            "environment_creation": created, "checks": declared, "results": results,
            "environment_before": initial_environment, "environment_after": final_environment,
            "environment_metadata_complete": metadata_complete,
            **({"node_runtimes": {"before": node_before, "after": node_after}} if uses_node else {}),
            **({"cargo_runtimes": {"before": cargo_before, "after": cargo_after}} if uses_cargo else {}),
            "installation_copy": {"files": len(copy_binding), "git_metadata": copy_head is not None,
                                  "unchanged": copy_unchanged},
            "isolation": {"new_venv": created["status"] == "passed", "system_site_packages": False,
                          **({"node_steps": sum(check["argv"][0] in NODE_PROGRAMS for check in declared),
                              "npm_cache_in_scratch": True} if uses_node else {}),
                          **({"cargo_steps": sum(check["argv"][0] in CARGO_PROGRAMS for check in declared),
                              "cargo_target_in_environment": True} if uses_cargo else {}),
                          "cwd_outside_checkout": True, "built_from_copy": True,
                          "python_path_inherited_by_default": False,
                          "environment_removed_after_run": True},
            "limitations": [
                "Installation checks are caller-supplied evidence, not an original behavior comparison.",
                "Commands see a copy of tracked and unignored files: ignored local files are absent, "
                "and build output written there is discarded.",
                "A fresh Python environment is not an OS sandbox; explicit commands have user permissions.",
                "Explicit environment overrides can broaden imports; use runtime constraints for target namespaces.",
                "An installation pass does not prove pretrained accuracy, convergence or full compatibility.",
                *(["A step that starts with {node} or {npm} runs the Node found on its PATH, not a fresh one: what "
                   "it installs goes where the step says ({environment} is empty at the start), and node_runtimes "
                   "records which Node and npm ran."] if uses_node else []),
                *(["A step that starts with {cargo} runs the Cargo found on its PATH, with CARGO_TARGET_DIR in "
                   "{environment}/cargo-target (discarded with the environment) and cargo_runtimes recording "
                   "which Cargo ran."] if uses_cargo else []),
            ],
        }
    if destination:
        checks_api._write_json(destination, report)
        report["report_path"] = str(destination)
    return report


def create_run_report(path, verification_path, installation_path=None, output=None, html_output=None,
                      site_output=None, mapping=None, *, auto_repair=True, runner_argv=None,
                      repair_state_root=None, max_attempts=None, job_timeout=7200,
                      runner_timeout=3600):
    """Repair completed behavior failures, then render current, bound evidence.

    ``auto_repair=False`` renders saved evidence only. Repairs preserve the caller
    checkout and frozen expectations in separate worktrees and retain failed runs.
    """
    destination = _output_path(output)
    # All public artifact paths are relative to the caller's working directory,
    # consistently with the original report API and CLI output arguments.
    verification_path = Path(verification_path).expanduser().absolute()
    if installation_path is not None:
        installation_path = Path(installation_path).expanduser().absolute()
    # Reject stale/mismatched records before invoking a runner or creating state.
    _render_run_report(path, verification_path, installation_path=installation_path)
    from .standalone_repair import repair_saved_verification
    verified = repair_saved_verification(path, verification_path,
        installation_path=installation_path, auto_repair=auto_repair, allow_execution=True,
        runner_argv=runner_argv, repair_state_root=repair_state_root, max_attempts=max_attempts,
        job_timeout=job_timeout, runner_timeout=runner_timeout)
    repair = verified["repair"]
    candidate = repair["candidate_path"]
    changed = Path(candidate).resolve() != Path(path).expanduser().resolve()
    report = _render_run_report(candidate, repair["verification_path"],
        installation_path=repair.get("installation_path"), html_output=html_output,
        site_output=site_output, mapping=verified.get("repair_mapping") if changed else mapping)
    report["repair"] = repair
    if changed and mapping is not None and not verified.get("repair_mapping"):
        report["limitations"].append("Previous candidate ownership mapping was not reused after repair; unmapped ownership remains unknown.")
    if destination:
        checks_api._write_json(destination, report)
        report["report_path"] = str(destination)
    return report


def _render_run_report(path, verification_path, installation_path=None, html_output=None,
                       site_output=None, mapping=None):
    """Bind saved evidence to the current source, tests and dependencies without executing it."""
    root = Path(path).expanduser().resolve(strict=True)
    verification = _read_record(verification_path)
    if verification.get("operation") != "capability_verification":
        raise ValueError("Expected a saved capability_verification result")
    plan = verification.get("plan")
    if not isinstance(plan, dict) or plan.get("operation") != "capability_plan":
        raise ValueError("Verification has no original capability plan")
    identity = bound_identity(root, verification)
    installation = None
    if installation_path:
        installation = _read_record(installation_path)
        if installation.get("operation") != "installation_check":
            raise ValueError("Expected an installation_check evidence record")
        for key in ("repository_id", "candidate_source_sha256", "candidate_contract_sha256"):
            if installation.get(key) != identity[key]:
                raise ValueError("Installation evidence belongs to different candidate code: " + key)
        if installation.get("git_head") != identity["git_head"]:
            raise ValueError("Installation evidence belongs to a different candidate Git revision")
    from .obligations import build_obligation_ledger

    status = verification.get("status", "unverified")
    # A rewrite is delivered only with a passing candidate-bound installation.
    if status == "checks_passed" and (installation or {}).get("status") != "passed":
        status = "unverified"
    report = {
        "schema_version": 1, "operation": "run_report", **identity,
        "status": status,
        "budget_status": verification.get("budget_status", "unverified"),
        "manifest_sha256": plan.get("manifest_sha256"),
        "plan_sha256": verification.get("plan_sha256"),
        "selection": plan.get("selection"),
        "mode": plan.get("mode"),
        "scope_policy": plan.get("scope_policy"),
        "source_budget": plan.get("source_budget"),
        "estimated_size": None, "actual_size": verification.get("actual_size"),
        "verification": verification, "installation": installation,
        "delivery": {"installation_status": installation.get("status") if installation else "not_run",
                     "source_editing": "graph_guided_independent_rewrite",
                     "branch_publication": "explicit_host_agent_action"},
        "packaging_validation": {
            "status": installation.get("status", "not_run") if installation else "not_run",
            "dependency_changes_require_review": bool(verification.get("dependency_changes")),
            "full_dependency_equivalence_established": False,
        },
        "limitations": list(verification.get("limitations", [])) + [
            "Saved reports are local evidence, not signed attestations.",
            "Passing selected checks does not establish full upstream behavioral equivalence.",
        ],
        # Recompute from the bound core observations, rather than trusting a saved badge.
        "obligation_ledger": build_obligation_ledger(verification),
    }
    if site_output:
        from .report_site import write_report_site
        report["site"] = write_report_site(root, verification, site_output,
                                           installation=installation, mapping=mapping)
    if html_output:
        from .viewer import write_capability_view
        from .report_site import build_report_data
        install_results = installation.get("results", []) if installation else []
        summary = {
            "status": installation.get("status", "failed") if installation else "not_run",
            "checks_passed": sum(item.get("status") == "passed" for item in install_results),
            "checks_total": len(install_results),
            "environment_metadata_complete": bool(installation and installation.get("environment_metadata_complete")),
        }
        report["html_path"] = write_capability_view(plan, html_output,
            {**verification, "installation_evidence": summary},
            report=build_report_data(root, verification, installation=installation, mapping=mapping))
    return report
