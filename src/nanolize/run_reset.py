# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Reset nanolize's own artifacts for one repository, back to before discovery.

Only what nanolize created for that repository is removed: its working roots beside it,
``nanolize-runs/<repository>[-N]`` and the older ``<repository>-nanolize[-N]`` layout (run
state, notes and the test environment), the services and jobs recorded in them, and the job worktrees
and result branches (``codex/nanolize-<job id>``, ``claude/nanolize-<job id>`` where Claude Code
wrote the result, ``agy/nanolize-<job id>`` for Antigravity CLI, ``pi/nanolize-<job id>`` for Pi, or
``omp/nanolize-<job id>`` for OMP)
those jobs added to the repository. The
repository's own files, other branches and uncommitted changes are never touched, and
Codex conversations are left to the user. The default is a dry run; ``yes=True`` acts.

The repository is the user's, and so is every worktree of it that no job made. A job's worktree
is removed by its path (``git worktree remove``), whether or not its folder is still there;
``git worktree prune`` is never run: it drops every worktree whose folder is not there at that
moment, one of the user's on a disk that is not mounted among them.
"""

from __future__ import annotations

import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import time

from .codex_trust import forget_job_trust
from .records import read_json
from .execution import BRANCH_PREFIXES, JOB_ID, TERMINAL
from .execution_backends import EXITED, heartbeat, on_this_machine, process_matches
from .repository import run_git

KNOWN_ENTRIES = {"state", "notes", "test-env"}
RUNS_DIRECTORY = "nanolize-runs"
# What a job's directory holds of worktrees of the repository beside ``worktree`` (the candidate, on the job's
# branch): the original and the scope baseline's tree, both detached (job_tools.freeze, scope_baseline.TREE).
JOB_TREES = {"original-worktree", "scope-baseline"}
FORK = re.compile(r"([a-f0-9]{32})-fork-([a-f0-9]{8})\Z")  # a fork's branch behind the prefix (job_debug.fork)
REVIEW_OR_RUN = re.compile(r"[a-f0-9]{32}\Z")
CANCEL_WAIT = 30  # seconds a cancelled job gets to reach a terminal status


class _Advice(ValueError):
    """An error of the reset whose text says what the owner can do and names a path whole: it is
    reported as it is, where any other error is cut to a line's length."""


def _maybe(path):
    """A record, or None when absent or unreadable: reset works on leftovers, which may be damaged."""
    try:
        return read_json(path)
    except (OSError, ValueError):
        return None


def _git(repo, *argv):
    """repository.run_git with text output; a failure raises with git's message for the reset's errors."""
    result = run_git(repo, *argv)
    result.stdout = os.fsdecode(result.stdout)
    if result.returncode:
        raise ValueError(f"git {' '.join(argv)} failed: {os.fsdecode(result.stderr).strip()[:200]}")
    return result


def _size(path):
    total = 0
    for root, _, names in os.walk(path, followlinks=False):
        for name in names:
            try:
                total += os.lstat(os.path.join(root, name)).st_size
            except OSError:
                pass
    return total


def _branch_job(name):
    """The job id in the name of a job's result branch, or None for any other branch."""
    return next((name[len(prefix):] for prefix in BRANCH_PREFIXES if name.startswith(prefix)), None)


def _lists_locks(repo):
    """Whether this Git's list of worktrees says which of them are locked: from Git 2.31. False
    where the version cannot be read."""
    version = re.search(r"(\d+)\.(\d+)", os.fsdecode(run_git(repo, "version").stdout))
    return version is not None and (int(version.group(1)), int(version.group(2))) >= (2, 31)


def _registered(repo):
    """The worktrees Git lists for the repository, the repository's own first: for each its
    ``path`` as Git lists it, its ``branch`` where one is checked out, and ``locked`` where it is.

    With NUL between the fields where this Git can (2.36), so that no character of a path is taken
    for the end of a line; an older Git's lines are cut at line feeds alone. ``lock_known``:
    whether this Git's list says which worktrees are locked (_lists_locks). Where it does not,
    no ``locked`` in a worktree's lines does not show that nobody locked it."""
    listed = run_git(repo, "worktree", "list", "--porcelain", "-z")
    whole = listed.returncode == 0
    if whole:
        fields = os.fsdecode(listed.stdout).split("\0")
    else:
        fields = _git(repo, "worktree", "list", "--porcelain").stdout.split("\n")
    lock_known = whole or _lists_locks(repo)
    found, block = [], {}
    for field in fields + [""]:
        if field.startswith("worktree "):
            block = {"path": field[len("worktree "):], "lock_known": lock_known}
        elif field.startswith("branch "):
            block["branch"] = field[len("branch "):].removeprefix("refs/heads/")
        elif field.split(" ")[0] == "locked":
            block["locked"] = True
        elif not field and block:
            found.append(block)
            block = {}
    return found


def _candidate_of(block):
    """The directory of the job whose candidate worktree the listed worktree ``block`` is, going
    by the two names nanolize gives and nobody else does: the folder is ``<job id>/worktree`` and
    the branch checked out in it is that job's (``<prefix><job id>``), or the folder is
    ``<job id>-<suffix>/worktree`` and the branch that fork's. None for any other worktree.

    A job's branch alone does not show a worktree to be a job's (its owner can check a result out
    in a worktree of their own), and neither does a folder's name."""
    location, job = Path(block["path"]), _branch_job(block.get("branch") or "")
    if location.name != "worktree" or job is None:
        return None
    fork = FORK.fullmatch(job)
    folder = fork.group(1) + "-" + fork.group(2) if fork else job if JOB_ID.fullmatch(job) else None
    return location.parent if folder is not None and location.parent.name == folder else None


def _is_nanolize_root(root):
    state = root / "state"
    return any(marker.exists() for marker in (state / "runs", state / "reviews", state / "jobs",
                                              root / "test-env" / "nanolize-environment.json", root / "notes"))


def _input_records(root):
    """The records of the input worktrees that lie in the working root ``root`` (input_branch:
    ``state/input/<id>/input.json``, each beside its worktree): a job that runs from one names
    that worktree as its repository, and the record says which repository it is a worktree of
    and which branch nanolize made for it. Only a record that is one of nanolize's own
    (input_branch.recorded: its place, its id and its branch's name agree)."""
    from .input_branch import DIRECTORY, RECORD, recorded
    found = []
    for record in sorted((root / "state" / DIRECTORY).glob("*/" + RECORD))[:500]:
        worktree = (_maybe(record) or {}).get("worktree")
        saved = recorded(worktree) if isinstance(worktree, str) else None
        if saved is not None:
            found.append(saved)
    return found


def _recorded_repositories(root):
    """Repository paths that this working root's own records name (jobs, run pages, test env).
    A path that is, or lies in, an input worktree of this root stands for the repository that
    worktree belongs to (_input_records): the run's repository was that worktree, in this
    root's own state, and the repository its owner works in is the one the records are of."""
    inputs = {Path(saved["worktree"]).resolve(): Path(saved["repository"]).resolve() for saved in _input_records(root)}

    def repository(value):
        path = Path(value).resolve()
        return next((owner for worktree, owner in inputs.items() if path == worktree or path.is_relative_to(worktree)),
                    path)
    paths = set()
    for config in sorted((root / "state" / "jobs" / "jobs").glob("*/config.json"))[:500]:
        job = _maybe(config) or {}
        if isinstance(job.get("pair"), dict) and job["pair"].get("role") == "draft":
            continue  # a draft job runs on the second clone of its pair, which lies in this root's own state
        paths.add(job.get("root"))
    for run in sorted((root / "state" / "runs").glob("*/run.json"))[:500]:
        paths.add((_maybe(run) or {}).get("repository"))
    paths.add((_maybe(root / "test-env" / "nanolize-environment.json") or {}).get("repository"))
    return {repository(value) for value in paths if isinstance(value, str) and value}


def _ownership(repo, root, numbered):
    """None when the root belongs to this repository, otherwise the reason to leave it alone.

    A name alone is weak evidence: nanolize-runs/demo-2 is both demo's second run and the default
    root of a sibling repository called demo-2. Recorded repository paths decide when present.
    The older <repository>-nanolize-N names cannot be another repository's default root.
    """
    if (root / ".git").exists():
        return "it contains .git, so it is a repository rather than a working root"
    recorded = _recorded_repositories(root)
    others = sorted(str(path) for path in recorded if path != repo)
    if others:
        return "its records name another repository: " + ", ".join(others[:3])
    if not recorded and numbered and (repo.parent / numbered).exists():
        return (f"a sibling folder is also named {numbered} and no record names a repository; "
                "pass it with --working-root if it is this repository's")
    return None


def _candidate_roots(repo, extra):
    legacy = re.compile(re.escape(repo.name) + r"-nanolize(-[0-9]{1,3})?\Z")
    current = re.compile(re.escape(repo.name) + r"(-[0-9]{1,3})?\Z")
    runs = repo.parent / RUNS_DIRECTORY
    found, skipped = [], []
    candidates = {}  # root -> the sibling name it could also belong to, or None
    for child in sorted(repo.parent.iterdir()):
        if legacy.fullmatch(child.name):
            candidates[child] = None
    if runs.is_dir() and not runs.is_symlink():
        for child in sorted(runs.iterdir()):
            match = current.fullmatch(child.name)
            if match:
                candidates[child] = child.name if match.group(1) else None
    explicit = []
    for value in extra:
        root = Path(value).expanduser().absolute()
        if root.is_symlink():
            raise ValueError(f"Working root is a symbolic link: {root}")
        root = root.resolve()
        if root == repo or root.is_relative_to(repo) or repo.is_relative_to(root):
            raise ValueError(f"Working root must be outside the repository and not contain it: {root}")
        others = sorted(str(path) for path in _recorded_repositories(root) if path != repo)
        if others:
            raise ValueError(f"Working root {root} records another repository: {', '.join(others[:3])}")
        if (root / ".git").exists():
            raise ValueError(f"Working root {root} contains .git; it looks like a repository")
        explicit.append(root)
    for root in explicit:
        candidates[root] = None  # named by the caller
    for root, numbered in candidates.items():
        if root.is_symlink() or not root.is_dir():
            skipped.append({"path": str(root), "reason": "not a directory"})
        elif not _is_nanolize_root(root):
            skipped.append({"path": str(root), "reason": "no nanolize state, notes or test environment"})
        elif (reason := _ownership(repo, root, numbered)) is not None:
            skipped.append({"path": str(root), "reason": reason})
        else:
            found.append(root)
    return found, skipped


def _services(root):
    """Run pages, reviews and jobs recorded under one working root."""
    state = root / "state"
    runs = [path.name for path in sorted((state / "runs").glob("*")) if REVIEW_OR_RUN.fullmatch(path.name)
            and (_maybe(path / "receipt.json") or {}).get("status") == "ready"]
    reviews = [path.name for path in sorted((state / "reviews").glob("*")) if REVIEW_OR_RUN.fullmatch(path.name)
               and (_maybe(path / "receipt.json") or {}).get("status") == "ready"]
    jobs = []
    for path in sorted((state / "jobs" / "jobs").glob("*")):
        if JOB_ID.fullmatch(path.name):
            status = (_maybe(path / "public.json") or {}).get("status")
            jobs.append({"job_id": path.name, "status": status, "active": status not in TERMINAL})
    return {"run_pages": runs, "reviews": reviews, "jobs": jobs}


def _owned_processes(roots):
    """Live processes whose output goes to a service or worker log inside these roots (Linux)."""
    found, me = [], os.getuid()
    for entry in Path("/proc").iterdir() if Path("/proc").is_dir() else ():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            if entry.stat().st_uid != me:
                continue
            target = Path(os.readlink(entry / "fd" / "1"))
            command = (entry / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        if "nanolize" in command and any(target.is_relative_to(root) for root in roots):
            found.append({"pid": int(entry.name), "command": command[:120]})
    return found


def _job_may_run(job_dir):
    """Whether a job that could not be cancelled might still be running.

    A local worker or one of its recorded child processes counts while its start time and owner
    still match; a scheduler job cannot be ruled out from this machine. Nor can a local worker
    whose lease does not name this machine (another machine or container, or a lease that names
    none) by this machine's processes: the job's heartbeat says whether one of those lives
    (execution_backends.heartbeat, asked once for the job: it may watch before it says no).
    """
    unseen = []
    for lease in sorted(Path(job_dir).glob("launches/*/lease.json")):
        handle = _maybe(lease)
        if not isinstance(handle, dict):
            continue
        if handle.get("kind") != "local":
            return True
        here = on_this_machine(handle)
        children = (_maybe(lease.parent / "children.json") or {}).get("processes")
        if here is not False and (process_matches(handle) or any(
                isinstance(child, dict) and process_matches(child)
                for child in (children if isinstance(children, list) else []))):
            return True
        if not here and not (lease.parent / EXITED).is_file():  # a worker that said it ended is none that may run
            unseen.append(lease)
    if unseen and heartbeat([*unseen, Path(job_dir) / "budget.json"])["alive"]:
        return True
    return bool(_owned_processes([Path(job_dir)]))


def plan_reset(path, working_roots=()):
    """What a reset would do; reads only."""
    repo = Path(path).expanduser().resolve(strict=True)
    if not repo.is_dir():
        raise ValueError("path must be the repository directory")
    top = run_git(repo, "rev-parse", "--show-toplevel")
    if top.returncode or Path(os.fsdecode(top.stdout).strip()).resolve() != repo:
        raise ValueError("path must be the top level of a Git repository")
    roots, skipped = _candidate_roots(repo, working_roots)
    services = {str(root): _services(root) for root in roots}
    job_ids = {job["job_id"] for value in services.values() for job in value["jobs"]}
    worktrees, left, current = [], [], None
    for block in _registered(repo):
        location = Path(block["path"])
        if location == repo:
            current = block.get("branch")
        # A job's: in what a reset removes of a working root found for this repository (whether or not its
        # folder is still there), not anywhere else in that root: what else lies there is the user's.
        elif any(location.is_relative_to(root / name) for root in roots for name in KNOWN_ENTRIES):
            worktrees.append(block)
        # A worktree whose folder is gone and that nobody locked (a lock is how Git is told that a folder
        # will be back): one of a job's where its names say so, below.
        elif not os.path.lexists(location) and not block.get("locked"):
            left.append(block)
    # What Git keeps of the worktrees of a job whose folders went without Git: its working root was deleted
    # by hand, or moved. No folder is left to find them by; the candidate's is known by its names
    # (_candidate_of), and the job's other trees by lying beside it. What Git keeps of them stands in the way
    # of deleting the job's branch, and only a prune cleared it before.
    gone = {directory for directory in map(_candidate_of, left) if directory is not None}
    records = [block for block in left if _candidate_of(block) is not None
               or (Path(block["path"]).name in JOB_TREES and Path(block["path"]).parent in gone)]
    listed = _git(repo, "branch", "--format=%(refname:short)", "--list", *(prefix + "*" for prefix in BRANCH_PREFIXES))
    branches = [name for name in listed.stdout.split() if _branch_job(name) in job_ids]
    # The input branches nanolize made for this repository in the roots that go (their records are in those
    # roots, and their worktrees among the ones removed above): a reset takes the repository back to before
    # the run, so they go with the jobs' branches. Never a branch of that name that no record of these roots
    # names: the name alone does not make a branch nanolize's.
    from .input_branch import PREFIX
    made = {saved["branch"] for root in roots for saved in _input_records(root) if Path(saved["repository"]).resolve() == repo}
    names = [name for name in _git(repo, "branch", "--format=%(refname:short)", "--list", PREFIX + "*").stdout.split()
             if name in made]
    branches += names
    # Each with the commit it is at, and whether a branch that stays holds that commit: where none does, what
    # was committed on the input branch (test files a host wrote, recovered ones) is on no branch afterwards,
    # and ``git branch <name> <commit>`` is what brings it back while Git has the commit.
    inputs = []
    for name in names:
        commit = _git(repo, "rev-parse", "--verify", "refs/heads/" + name).stdout.strip()
        holding = _git(repo, "for-each-ref", "--format=%(refname:short)", "--contains", commit, "refs/heads").stdout.split()
        inputs.append({"branch": name, "commit": commit, "held_elsewhere": any(other not in branches for other in holding)})
    if current in branches:
        raise ValueError(f"The repository has {current} checked out; switch branches before resetting")
    changes = [line for line in _git(repo, "status", "--porcelain").stdout.splitlines() if line.strip()]
    return {
        "schema_version": 1, "operation": "reset_plan", "repository": str(repo),
        # Only nanolize's own entries go; everything else, dotfiles included, is the user's.
        "working_roots": [{"path": str(root), "bytes": _size(root),
                           "remove": sorted(name for name in os.listdir(root) if name in KNOWN_ENTRIES),
                           "keep_unknown": sorted(name for name in os.listdir(root) if name not in KNOWN_ENTRIES)}
                          for root in roots],
        "services": services, "processes": _owned_processes(roots),
        # What Git removes by its path: a job's worktrees. Those of "worktree_records" among them are ones
        # whose folders are gone and that lie in no working root found, so only what Git keeps of them goes.
        "worktrees": [item["path"] for item in worktrees + records],
        "worktree_records": [item["path"] for item in records], "branches": branches,
        # Those of ``branches`` that are input branches (input_branch): what was committed on one before a job
        # (recovered test files, tests a host wrote) goes with it, as the jobs' result branches go. Each with
        # its ``commit`` and whether a branch that stays holds it (``held_elsewhere``).
        "input_branches": inputs,
        "codex_trust": forget_job_trust(roots, dry_run=True),
        "repository_changes_left_untouched": changes[:50], "skipped": skipped,
        "limitations": ["Codex conversations are not touched; close or stop them yourself.",
                        "The repository's own files and branches are never modified."],
    }


def _remove_worktree(repo, location, record_only):
    """Have Git remove the one worktree at ``location``, a path as Git lists it, with what Git
    keeps of it: its folder where there is one, and what Git keeps alone where the folder is gone.
    Never a prune, which would also drop every other worktree whose folder is not there now.

    ``record_only``: the worktree was planned because its folder was gone (the plan's
    "worktree_records"). It is left, with an error, where a folder is there by now: Git would
    delete it with what is in it, and the folder is in no working root found.

    Any other is in a working root found for this repository, in what the reset deletes of it.
    Git refuses to remove one whose ``.git`` entry is no longer the file Git wrote (code that ran
    in the tree took it away, overwrote it, made a repository of its own there, or put a file or
    a link in the folder's place). What is at the path is the job's, so it goes first and Git is
    asked again for what it keeps: a folder with what is in it; a file or a link by itself, so
    that nothing a link leads to is touched. Not where somebody locked the worktree, and not
    where this Git's list cannot say whether somebody did (_registered); not where the path leads
    through a link above its last name (what it ends in is then elsewhere). In the last two the
    error says what the owner can do, since no later reset gets further by itself.

    Git is not asked at all while a link is in the folder's place: Git follows a link at the end
    of the path, and where the folder it leads to holds the worktree's ``.git`` file Git takes
    that folder for the worktree and deletes what is in it."""
    if record_only and os.path.lexists(location):
        raise ValueError("its folder is there again, so it was left as it is")
    if os.path.islink(location):
        refused, said = ValueError("a link is in the place of its folder"), ""  # Git was not asked
    else:
        try:
            _git(repo, "worktree", "remove", "--force", location)
            return
        except ValueError as error:
            refused, said = error, f" Git: {error}"
    listed = next((block for block in _registered(repo) if block["path"] == location), None)
    if record_only or listed is None or not os.path.lexists(location):
        raise refused
    if listed.get("locked"):
        raise ValueError(f"{refused}, and the worktree is locked: it was left as it is") if os.path.islink(location) else refused
    above = os.path.dirname(location)
    if os.path.realpath(above) != above:
        branch = listed.get("branch")
        raise _Advice("its path leads through a link, so nothing was deleted there. Take the link away (not "
                      "what it leads to) and run reset again"
                      + (f"; where the branch {branch} is still there after that, delete it yourself (git branch -D)"
                         if branch else "")
                      + f". The worktree: {location}.{said}")
    if not listed.get("lock_known"):
        raise _Advice("this Git does not say whether the worktree is locked, so what is at its path was left. If "
                      "it is not locked, delete that yourself and run reset again. The worktree: "
                      f"{location}.{said}")
    if os.path.islink(location) or not os.path.isdir(location):
        os.unlink(location)
    else:
        shutil.rmtree(location)
    _git(repo, "worktree", "remove", "--force", location)


def _delete_branch(repo, branch, planned):
    """Delete the job's branch ``branch``. Git refuses while a worktree has it checked out; where
    that is none of those this reset removes (``planned``), the error says which and what its
    owner can do. The reset leaves it: it is the owner's, also where its folder is gone. The
    advice is to remove that one worktree by its path, which Git does for a folder that is gone
    too; never a prune, which drops every other worktree whose folder is away as well."""
    try:
        _git(repo, "branch", "-D", branch)
    except ValueError:
        held = next((block["path"] for block in _registered(repo) if block.get("branch") == branch), None)
        if held is None or held in planned:
            raise
        raise _Advice("a worktree this reset does not remove has it checked out: " + held
                      + ("" if os.path.lexists(held) else " (its folder is not there)")
                      + ". If that worktree is not needed, remove it alone, by this path (git worktree remove), "
                        "and run reset again") from None


def reset(path, working_roots=(), yes=False):
    """Dry run unless yes=True; then stop and cancel, and remove and delete what the plan lists."""
    plan = plan_reset(path, working_roots)
    if not yes:
        return {**plan, "status": "dry_run"}
    from .execution import ExecutionController
    from .execution_server import stop_execution_review
    from .run_dashboard import stop_run_dashboard
    repo, done, errors = Path(plan["repository"]), [], []
    roots = [Path(item["path"]) for item in plan["working_roots"]]
    owner = {job["job_id"]: Path(root) for root, value in plan["services"].items() for job in value["jobs"]}
    blocked = set()  # roots whose job state must survive: a rerun needs it to find leftover work

    def attempt(label, action, root=None):
        try:
            note = action()
            done.append(f"{label}: {note}" if isinstance(note, str) else label)
        except (OSError, ValueError, RuntimeError, KeyError, subprocess.SubprocessError) as error:
            if isinstance(error, _Advice):
                errors.append(f"{label}: {error}")
            else:
                errors.append(f"{label}: {type(error).__name__}: {str(error)[:400]}")
            if root is not None:
                blocked.add(root)

    for root, value in plan["services"].items():
        state = Path(root) / "state"
        for job in value["jobs"]:
            if job["active"]:
                def cancel(job_id=job["job_id"]):
                    try:
                        controller = ExecutionController.from_saved(state / "jobs", job_id, allow_execution=True)
                        record = controller.cancel(job_id)
                        deadline = time.monotonic() + CANCEL_WAIT
                        while record.get("status") not in TERMINAL and time.monotonic() < deadline:
                            time.sleep(0.5)
                            record = (controller.cleanup(job_id) if record.get("cleanup_pending")
                                      else controller.status(job_id))
                        if record.get("status") not in TERMINAL:
                            raise RuntimeError(f"it did not stop within {CANCEL_WAIT} s")
                    except Exception as error:  # a corrupt or foreign record can fail in any way
                        # Unloadable or stale state must not block reset forever; only a job that
                        # may really still be running keeps its root for a later rerun.
                        if _job_may_run(state / "jobs" / "jobs" / job_id):
                            raise RuntimeError(f"{error}; it may still be running") from error
                        return f"not running, so its state is removed ({type(error).__name__}: {str(error)[:160]})"
                attempt("cancel job " + job["job_id"][:8], cancel, Path(root))
        for review_id in value["reviews"]:
            attempt("stop review " + review_id[:8], lambda review_id=review_id: stop_execution_review(state, review_id))
        for run_id in value["run_pages"]:
            attempt("stop run page " + run_id[:8], lambda run_id=run_id: stop_run_dashboard(state, run_id))
    for process in _owned_processes(roots):
        attempt(f"stop process {process['pid']}", lambda pid=process["pid"]: os.kill(pid, signal.SIGTERM))
    for location in plan["worktrees"]:
        where = next((root for root in roots if Path(location).is_relative_to(root)), None)
        attempt("remove worktree " + Path(location).parent.name[:8],
                lambda location=location: _remove_worktree(repo, location, location in plan["worktree_records"]), where)
    made = {item["branch"]: item for item in plan["input_branches"]}
    for branch in plan["branches"]:
        # An input branch is said with the commit it was at, so that nothing on it is lost without a word.
        label = "delete branch " + branch + ("" if branch not in made else " (it was at " + made[branch]["commit"] + (
            "" if made[branch]["held_elsewhere"] else "; no branch holds that commit now: git branch " + branch + " "
            + made[branch]["commit"] + " brings it back") + ")")
        attempt(label, lambda branch=branch: _delete_branch(repo, branch, plan["worktrees"]),
                owner.get(_branch_job(branch)))
    time.sleep(0.5 if roots else 0)
    for item in plan["working_roots"]:
        root = Path(item["path"])
        if root in blocked:
            errors.append(f"kept {root}: an earlier step for its jobs failed; resolve it and run reset again "
                          "(if you stopped a scheduler job yourself, delete this folder by hand)")
            continue
        for name in item["remove"]:
            target = root / name

            def remove(target=target):
                if target.is_symlink() or target.is_file():
                    target.unlink()
                elif target.exists():
                    shutil.rmtree(target)
            attempt("delete " + str(target), remove)
        if not item["keep_unknown"]:
            attempt("delete " + str(root), lambda root=root: root.rmdir())
    if plan["codex_trust"]:  # only folders that were deleted: their jobs are over
        deleted = [root for root in roots if root not in blocked]
        attempt("forget Codex trust for job folders", lambda: f"{len(forget_job_trust(deleted))} removed")
    runs = repo.parent / RUNS_DIRECTORY
    if runs.is_dir() and not runs.is_symlink() and not any(runs.iterdir()):
        attempt("delete " + str(runs), runs.rmdir)
    status = "reset" if not errors else "partial"
    return {**plan, "operation": "reset", "status": status, "done": done, "errors": errors}
