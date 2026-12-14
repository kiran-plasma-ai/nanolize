# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Two jobs for one run: the main job and its draft job.

A run whose owner asks for it (``pair`` on) is two jobs submitted together
(ExecutionController.submit); a run whose owner says nothing is one job, whatever its size and
wherever its checks run. The main job freezes the
contract (the baseline, the designed tests, the seal) and does everything after the first
implementation exists. The draft job writes that first implementation meanwhile, on a second
clone of the repository that the program makes, and stops: it designs no test, compares nothing
and never delivers. While the owner's parallel mode is on it does not stop there: until the main
job has sealed it compares what it wrote with the original's own checks and repairs what fails
(strategies.advice.planned), which is evidence of nothing. After its seal the main job imports
the draft job's candidate (job_tools.pair.import_draft) and goes on as a single job would after
its own author call. Each job counts its own author attempts, behavior repairs, controller
rounds and time against the owner's limits; only the owner's token total is counted for the run:
the main job's count holds what its draft job used (execution._tokens_used).

Nothing of the draft job reaches the main job before the main job's seal, and nothing of it but
generated files, checked against what the draft job sealed, reaches it afterwards: the tests and
the baseline are made from the original alone. Each job's sessions are kept from the other's
clone and state (codex_boundary.private_paths).

A job's part in a pair is in its configuration, set when it is submitted and no part of its
owner's profile: ``config["pair"] = {"role": "main" | "draft", "partner_job_id", "partner_job_dir",
"partner_root"}``. A single job has no such key.

Where the main job's checks run decides what kind of pair it is. Where a scheduler can be used
they run on a compute node, away from the draft job's authors (executor, check_executor.bound).
Where no scheduler is installed on the machine, an owner who asks for two jobs gets them on that
machine all the same: a local pair (PLACE: HERE in both pair records, settled at the submission:
local_possible). Its main job's checks run on this machine like a single job's, beside the draft
job's sessions and checks, and nothing takes turns: what the gates of the freeze lose to time or
to instability meanwhile is listed in the delivery, not prevented. What keeps one job's files
from the other's sessions is what every pair has. What keeps their processes apart is found by
trying when the pair is made (processes) and kept in both pair records (PROCESSES).
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import uuid

KEY = "pair"  # in a job's configuration: its part in a pair (see the module docstring)
SETTING = "pairing"  # in an owner's configuration: "on" or "off" where the owner said which; absent: one job, as "off"
SETTINGS = ("on", "off")
CLONES = "pair-clones"  # in an ExecutionController's state: the second clones, one directory for each pair
CLONE_SECONDS = 1800  # what one Git command of the second clone may take (the copy of a large repository's objects)
ROLES = ("main", "draft")
READY = "draft_ready"  # a draft job's final status: the candidate its main job imports is saved and sealed
DRAFT = "draft"  # in a draft job's rewrite progress: {"ready": {...}} once finish_draft sealed it
IMPORT = "draft_import"  # in a main job's rewrite progress: how its import of the draft ended (import_draft)
# Seconds a main job's allocation on a compute node waits for the job's next batch, unless its owner
# says (check_executor keep_alive): between two batches of a freeze lie a design's sessions, and an
# allocation that ended meanwhile is another wait in the queue.
KEEP_ALIVE = 900
PLACE, HERE = "place", "here"  # in the pair record of a local pair: both jobs run their checks on this machine
# In the pair record of a local pair: how the sessions of its two jobs are kept from each other's processes
# (processes). ISOLATED: each session runs in a process space of its own. BY_INSTRUCTION: the machine
# gives none, and every session is told in its prompt to leave other processes alone.
PROCESSES, ISOLATED, BY_INSTRUCTION = "processes", "isolated", "by_instruction"
WARNINGS = "warnings"  # in the pair record of a local pair: what the submission found of the machine, each a sentence
# In the directory of a local pair's main job: the decisions its gates lost to time or to instability while
# the draft job was still working, one by one (job_tools.pair.beside_draft).
BESIDE = "pair-beside-draft.json"
# How much lower the processor priority of a local pair's draft job is than its main job's (os.nice): its
# worker's, and with it that of its sessions, their own commands, its checks and its preparation recipes.
# The gates of the main job's freeze decide what counts as a test; the draft job's work is evidence of
# nothing and can wait. Nothing under a container's processor quota changes by it, and no process without
# privilege raises its own priority again.
DRAFT_NICE = 10
# A machine below these gets a local pair all the same, with a warning in its first events and its result:
# two jobs' sessions, checks and builds share what it has.
CORES, MEMORY_GB = 8, 32
# The share of a machine's nominal memory that reads as "all of it": what the system reports leaves out what
# the kernel keeps for itself (a machine of 32 GB reads about 31.3 GiB), and such a machine is not "under 32".
MEMORY_READS = 0.95


class DraftIncomplete(RuntimeError):
    """A draft job cannot finish the first implementation: an author call of a scope failed, or
    the scopes were walked and one has no saved files. The job ends failed and offers no resume
    (its main job writes the first implementation itself: import_draft's unavailable). Not raised
    in parallel mode, where the draft job's comparison shows what is missing."""


def role(config):
    """The job's part in a pair: "main", "draft", or None for a single job."""
    found = (config.get(KEY) or {}).get("role")
    return found if found in ROLES else None


def partner(config):
    """The other job of the pair: ``{"job_id", "job_dir": Path, "root": Path}`` (its directory and
    the repository it runs on), or None for a single job."""
    if role(config) is None:
        return None
    pair = config[KEY]
    return {"job_id": pair["partner_job_id"], "job_dir": Path(pair["partner_job_dir"]),
            "root": Path(pair["partner_root"])}


def here(config):
    """Whether the job is one of a local pair: both jobs' checks run on this machine. False for a
    single job and for a pair whose main job checks on a compute node."""
    return role(config) is not None and config[KEY].get(PLACE) == HERE


def local_possible():
    """Whether an owner's two jobs, where no compute node can be used for the main job's checks,
    are made on this machine (a local pair): no scheduler is installed here
    (check_executor.scheduler_installed), and the system keeps a job's files from another job's
    sessions (not Windows, where nothing is confined). A machine whose scheduler is installed and
    cannot be used is a cluster with a fault, whose owner is told, as before; so is an owner who
    named the scheduler (check_executor.detect raises for that one before this is asked)."""
    from . import check_executor
    return os.name != "nt" and not check_executor.scheduler_installed()


# What a pair whose Codex sessions are isolated says of that, in its warnings: nothing of ours has run a whole
# Codex session inside the process space yet.
UNCONFIRMED = ("The Codex sessions of this pair are started in a process space of their own. That was tried at the "
               "submission with the Codex command line's own sandbox command inside it, under a session's "
               "permission profile; a whole Codex session inside it has not been run on any machine yet, so a "
               "session that fails to start there is this, and not the project.")


_OWN_ADAPTERS = ("nanolize.runners.claude_", "nanolize.runners.agy_", "nanolize.runners.pi_", "nanolize.runners.omp_")


def _adapter_isolates(argv):
    """Whether the Claude Code, Antigravity CLI, Pi or OMP adapter that ``argv`` starts puts its sessions into the sandbox
    program (its settings' ``sandbox``, the adapter's own block first, is not "none"). False
    where its settings cannot be read: what is not known is not called isolated."""
    named = next((part.split("=", 1)[1] for part in argv if isinstance(part, str) and part.startswith("--settings=")), None)
    if named is None and "--settings" in argv[:-1]:
        named = argv[argv.index("--settings") + 1]
    adapter = next((part.rpartition("_")[2] for part in argv
                    if isinstance(part, str) and part.startswith(_OWN_ADAPTERS)), None)
    try:
        settings = json.loads(Path(os.path.expanduser(named)).read_text(encoding="utf-8"))
        own = settings.get(adapter) if isinstance(settings.get(adapter), dict) else {}
        return (own.get("sandbox") or settings.get("sandbox") or "bwrap") != "none"
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def processes(commands=(), environment=None):
    """How the sessions of a local pair made now are kept from the other job's processes on this
    machine, found by trying (confinement.processes): ISOLATED where the sandbox program gives
    what it starts a process space of its own, BY_INSTRUCTION where it cannot (a container that
    allows no /proc of its own, a machine without the program). Settled when the pair is
    submitted and kept in both pair records, so that every session of both jobs is started the
    same way and the delivery says which it was.

    ``commands``: the job's runner commands (codex_boundary.runner_commands). ISOLATED is said
    only where it is known of every one of them, and BY_INSTRUCTION wherever it is not, which
    needs nothing of the machine and tells every session the same. A Codex session is isolated
    by starting it inside such a process space (codex_boundary.launch), and it makes a sandbox
    of its own for every command it runs, which has to start in there: tried now, under a
    session's permission profile and in ``environment``, a worker's
    (codex_boundary.sandbox_starts_apart). A Claude Code adapter isolates its sessions itself
    unless its settings switch its sandbox off. Of any other runner nothing says how it starts
    its session."""
    from . import check_sandbox, codex_boundary, confinement
    program = check_sandbox.program()
    if program is None or confinement.processes(program) != "own":
        return BY_INSTRUCTION
    tried = {}
    for argv in commands:
        if not argv:
            continue  # a role the job has no runner for
        if Path(str(argv[0])).name == "codex":
            if argv[0] not in tried:
                tried[argv[0]] = codex_boundary.sandbox_starts_apart(argv[0], environment)
            known = tried[argv[0]]
        elif any(isinstance(part, str) and part.startswith(_OWN_ADAPTERS) for part in argv):
            known = _adapter_isolates(argv)
        else:
            known = False
        if not known:
            return BY_INSTRUCTION
    return ISOLATED


def lower_priority(config):
    """Lower this process's processor priority by DRAFT_NICE where it is the worker of a local
    pair's draft job; whether it did. Called once, by the worker's own process as it starts
    (execution.main): everything the job starts inherits it."""
    if role(config) != "draft" or not here(config) or not hasattr(os, "nice"):
        return False
    try:
        os.nice(DRAFT_NICE)
    except OSError:
        return False
    return True


def designers_at_once(cores=None):
    """How many test designer sessions a job of a local pair runs at once where its owner names no
    number: two for each core this process may use, and two at least. A session waits for its
    model most of the time (in one recorded job a designer spent a fifth of its time in commands
    of its own), so two a core leave the designers' own commands under half of the cores, and
    the rest to the gates of the freeze and to the draft job. A job that is no part of a local
    pair runs one for each leaf, up to the design's own most (leaf_test_design._workers)."""
    from . import check_executor
    return max(2, 2 * (check_executor.cpu_quota() if cores is None else cores))


def memory_gb(meminfo="/proc/meminfo", cgroup="/sys/fs/cgroup/memory.max", own="/proc/self/cgroup", environ=None):
    """The memory this process may use, in GiB: the least of

    - the machine's (``meminfo``);
    - the limit of the control group this process is in and of every group above it. ``own`` is the
      process's own list of its groups: a group of version 2 (``0::/path``; its ``memory.max``) and
      the memory group of version 1 (``N:memory:/path``; its ``memory.limit_in_bytes``), read below
      the directory ``cgroup`` lies in, up to that directory itself (``cgroup`` is the file of the
      group this process sees as the first: a container's own);
    - what the scheduler gave the batch this process runs in (``environ``, this process's by default:
      Slurm's megabytes for the node, or for each processor times the batch's processors on this
      node), where the variables say that the node's own service started this process: a shell
      that only carries the variables of an allocation is not held to it.

    A batch on a shared node is in a group below the first (or in a group of version 1): the first
    group's file alone says the machine's memory there, of which a batch has a small part. None
    where nothing can be read."""
    found = []
    try:
        for line in Path(meminfo).read_text().splitlines():
            if line.startswith("MemTotal:"):
                found.append(int(line.split()[1]) * 1024)
    except (OSError, ValueError, IndexError):
        pass
    top = Path(cgroup).parent
    places = {(top, Path(cgroup).name)}
    try:
        for line in Path(own).read_text().splitlines():
            _, controllers, path = (line.split(":", 2) + ["", ""])[:3]
            if controllers and "memory" not in controllers.split(","):
                continue  # a group of version 1 that counts something else
            base, name = (top / "memory", "memory.limit_in_bytes") if controllers else (top, "memory.max")
            parts = [part for part in path.split("/") if part and part != ".."]
            places.update((base.joinpath(*parts[:count]), name) for count in range(len(parts) + 1))
    except OSError:
        pass
    for place, name in places:
        try:
            limit = (place / name).read_text().strip()
            if limit != "max":
                found.append(int(limit))
        except (OSError, ValueError):
            pass
    environ = os.environ if environ is None else environ
    if environ.get("SLURMD_NODENAME"):
        try:
            if environ.get("SLURM_MEM_PER_NODE"):
                found.append(int(environ["SLURM_MEM_PER_NODE"]) * 2 ** 20)
            elif environ.get("SLURM_MEM_PER_CPU") and environ.get("SLURM_CPUS_ON_NODE"):
                found.append(int(environ["SLURM_MEM_PER_CPU"]) * int(environ["SLURM_CPUS_ON_NODE"]) * 2 ** 20)
        except ValueError:
            pass
    found = [number for number in found if number > 0]
    return min(found) / 2 ** 30 if found else None


def machine_warnings(cores=None, memory=None):
    """What a local pair made now is warned of, as sentences: fewer than CORES cores or less than
    MEMORY_GB GiB of memory for this process. A warning and never a refusal: the owner asked for
    two jobs. [] for a machine that has both, and for what cannot be read."""
    from . import check_executor
    cores = check_executor.cpu_quota() if cores is None else cores
    memory = memory_gb() if memory is None else memory
    said = []
    if cores < CORES:
        said.append("This machine gives the two jobs " + str(cores) + (" core" if cores == 1 else " cores")
                    + " (fewer than " + str(CORES) + "): the gates of the main job's freeze share them with the "
                    "draft job's sessions, and more of their decisions may be lost to time.")
    if memory is not None and memory < MEMORY_GB * MEMORY_READS:
        said.append("This machine gives the two jobs " + str(round(memory, 1)) + " GiB of memory (less than "
                    + str(MEMORY_GB) + "): two jobs' checks and builds at once may run out of it, and a check the "
                    "system stops for that is run again once.")
    return said


def setting(value):
    """The owner's switch for two jobs, validated: "on", "off", or None for an owner who said
    nothing, which is one job as "off" is. (Before, a run whose owner said nothing was two jobs
    where its selection had 20,000 original tokens or more and a compute node could be used: an
    owner now gets a second job, and what it costs, only by asking for it.)"""
    if value is not None and value not in SETTINGS:
        raise ValueError("pair is on, off, or left out (left out: one job)")
    return value


def clone(root, commit, state_root):
    """A second clone of the repository ``root`` for a draft job, checked out at ``commit``:
    ``<state root>/pair-clones/<name>/<the repository's folder name>``. It is a repository of its
    own (its objects copied, no hard link and no alternate to the original, no remote): the two
    jobs of a pair then hold different execution locks and run at once, and nothing the draft job
    commits is in the original. Inside the state root, which is private to every session."""
    from .repository import git_source, run_git
    root = Path(root)
    source = git_source(root)
    if source is None:
        raise RuntimeError("The second clone could not be made: " + str(root) + " has no .git entry")
    target = Path(state_root) / CLONES / uuid.uuid4().hex[:12] / root.name
    target.parent.mkdir(mode=0o700, parents=True)
    try:
        # Git is started as everywhere (repository.run_git: no hooks, nothing inherited that names another
        # repository): the clone from the directory that will hold it, the rest on the clone itself.
        for step, place, arguments in (
                ("clone", target.parent, ("clone", "--quiet", "--no-hardlinks", "--no-checkout", str(source), str(target))),
                ("checkout", target, ("checkout", "--quiet", "--detach", commit)),
                ("remote", target, ("remote", "remove", "origin"))):
            done = run_git(place, *arguments, timeout=CLONE_SECONDS)
            if done.returncode:
                raise RuntimeError("The second clone could not be made (git " + step + "): "
                                   + done.stderr.decode(errors="replace").strip()[-300:])
    except subprocess.TimeoutExpired:
        shutil.rmtree(target.parent, ignore_errors=True)
        raise RuntimeError("The second clone could not be made within " + str(CLONE_SECONDS) + " seconds") from None
    except BaseException:
        shutil.rmtree(target.parent, ignore_errors=True)
        raise
    return target


def discard(clone_root):
    """Remove a second clone that no job was made for (``clone_root``, as clone returned it)."""
    shutil.rmtree(Path(clone_root).parent, ignore_errors=True)


def draft_config(config, clone_root, lock):
    """The configuration a draft job runs under, from its main job's owner configuration
    ``config``: the same manifest, base commit, selection inputs, runner, strategy settings,
    limits, overlap setting and carry list, on the second clone (``clone_root``, with its
    execution ``lock``). What a draft job never does is switched off: it designs and validates no
    test (no leaf test policy: its freeze is the workspace, one baseline without knockouts, the
    seal), runs its one baseline on this machine, checks no candidate and
    publishes nothing. Its runner is tried by the main job, not twice.

    A saved draft job is held to this function's result (ExecutionController.from_saved), so it
    depends on nothing but its arguments."""
    draft = json.loads(json.dumps(config))
    draft.update(root=str(clone_root), active_lock=str(lock), candidate_checks=[], installation_checks=[],
                 publish_remote=None, publish_remote_sha256=None, report_repository=None,
                 check_executor=executor({KEY: {"role": "draft"}}, draft["check_executor"]))
    for name in ("check_validation", "freeze_estimate", "runner_trial", "original_replay", "known_unstable_checks",
                 SETTING):
        draft.pop(name, None)
    return draft


def controller(config):
    """An ExecutionController for the other job of the pair, from that job's saved configuration:
    it reads the job's status as any status read does (a worker that is gone is found) and passes
    a cancellation or a hold on."""
    from .execution import ExecutionController
    other = partner(config)
    return ExecutionController.from_saved(other["job_dir"].parent.parent, other["job_id"], allow_execution=True)


def partner_status(config):
    """The public record of the other job of the pair as it is now: its status and, once it has
    one, its result; None for a single job or while the record cannot be read (it is replaced
    whole, so a reader that meets the moment between two versions reads again)."""
    other = partner(config)
    if other is None:
        return None
    try:
        return json.loads((other["job_dir"] / "public.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def executor(config, settings):
    """The check executor setting ``settings`` (check_executor.normalize's) as the job's part in a
    pair has it. A main job's checks run on a compute node and nowhere else, whatever its owner's
    ``auto``: the draft job's authors work on this machine meanwhile, and which tests pass the
    gates must not depend on their load. Its allocation waits KEEP_ALIVE seconds for the next
    batch unless the owner named a time. A draft job's checks (one baseline and, in parallel mode,
    its comparisons: no evidence of anything) run here. A single job's setting is returned as it is.

    The main job of a local pair (here) has no node: its checks run on this machine, with its
    owner's other settings, as a single job's do where no scheduler is installed."""
    part = role(config)
    if part == "main" and here(config):
        return {**settings, "kind": "local"}
    if part == "main":
        return {"keep_alive": KEEP_ALIVE, **settings, "kind": "slurm"}
    if part == "draft":
        return {key: value for key, value in settings.items() if key == "workers"} | {"kind": "local"}
    return settings


def main_sealed(config):
    """Whether the main job of this draft job's pair has sealed its contract: its import of the
    draft is then all it waits for, so a draft job that went on to compare and repair its first
    implementation (strategies.advice.planned) ends where it stands and hands over what it holds.
    Read from the main job's own records, as the main job reads the draft job's (job_tools.pair);
    only whether there is a checkpoint is asked, nothing of the main job's tests or baseline.
    False while it cannot be told (records that are being replaced, a main job that was never
    made), and in any job that is no draft job."""
    if role(config) != "draft":
        return False
    other = partner(config)
    try:
        from .job_tools import read_state
        theirs = json.loads((other["job_dir"] / "config.json").read_text(encoding="utf-8"))
        return read_state(theirs).checkpoint is not None
    except Exception:  # whatever keeps its records from being read now: asked again at the next step
        return False


def draft_ready(state):
    """What a draft job sealed when it ended (finish_draft: its first implementation complete, or
    in parallel mode the candidate it then held): the candidate, the plan's scopes and the digest
    of its generated files; None before that and in any other job. A draft job's mainline is done
    once this is set."""
    if role(state.config) != "draft":
        return None
    return (state.progress.get(DRAFT) or {}).get("ready")


def import_state(state):
    """How a main job's import of its draft ended, as its progress sealed it: a record whose
    ``outcome`` is "imported", "rejected" or "unavailable" (job_tools.pair.import_draft); None
    while the import has not been made, and in any other job.

    The save of the draft's files seals the record before its outcome is known ("pending") and
    the tool seals the outcome right after. A worker that died in between leaves the job itself to
    say which it was, and the record is completed from what that save left, whatever the job did
    since: the candidate that has the import's own attempt number (imported, ``candidate_id``),
    or none (the save refused the files: ``reason``, ``codes`` and ``rejected_paths`` from that
    attempt's record of the refusal). Its journal line then has no result."""
    if role(state.config) != "main":
        return None
    found = state.progress.get(IMPORT)
    if not found or found.get("outcome") != "pending":
        return found
    from .job_tools import ledger
    # A candidate is named after the attempt that made it (ledger.archive), and no other save has this number.
    imported = "candidate-" + str(found.get("attempt"))
    if any(item["id"] == imported for item in ledger.recorded(state.history, state.progress)):
        return {**found, "outcome": "imported", "candidate_id": imported}
    try:
        refused = json.loads((state.job_dir / "attempts" / str(found.get("attempt")) / "rejection.json").read_text())
    except (OSError, ValueError):
        refused = {}
    categories = refused.get("categories") or {}
    return {**found, "outcome": "rejected", "reason": refused.get("reason"),
            "codes": [code for code in (refused.get("reason"), *categories) if code],
            "rejected_paths": sorted({path for paths in categories.values() for path in paths})}
