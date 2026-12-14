# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owner-configured, persistent selection execution in isolated Git worktrees.

The public API accepts selection data only. Each job is an independent process;
runner configuration, private output and filesystem locations never enter the
public status record. This is local automation, not a sandbox or attestation.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import functools
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import uuid
import zlib
from urllib.parse import quote, urlsplit

from . import capability_verification as scoped
from .check_executor import CheckExecutorUnavailable
from . import verification as checks_api
from . import workflow
from . import prompts
from . import records
from . import rewrite
from . import runtime
from .repair_policy import (ANSI_SEQUENCE, BUDGET_STOPS, DEFAULT_MAX_BEHAVIOR_REPAIRS, DEFAULT_MAX_OPTIMIZATION_ATTEMPTS,
                            FROZEN_INPUT_ISSUES, STOP_REASONS,
                            behavior_repair_limit, classify_verification_failures, failing_tests, passed_tests,
                            repair_check_names, unstable_checks)
from . import rewrite_stages as stages
from .rewrite_policy import size_target_allows_delivery
from .modes import normalize_mode, validate_selection
from .effort_schema import _runner_model
from .capabilities import (USES, _plan_from_inventory, held_findings, plan_capabilities, selection_use,
                           source_inventory, require_reviewed_understanding, unused_lines)
from .repository import (checkout_root, collect_snapshot, empty_submodules, git_worktree,
                         is_private_state, note_lines, run_git, stops_every_reader, submodule_entries,
                         write_commit_tree)
from .viewer import write_capability_view
from .execution_backends import (execution_backend as make_backend, normalize_backend, file_lock,
                                 process_identity, process_matches, descendant_identities, terminate_owned_processes,
                                 WORKER_HEARTBEAT, EXITED)

JOB_ID = re.compile(r"[a-f0-9]{32}\Z")
# What a job's branch is named before the job's id: after the coding agent that writes the result, as
# that agent names the branches it makes itself. The first unless the author is one of nanolize's own
# adapters (Claude Code, Antigravity CLI, Pi, OMP), each of which has its own.
BRANCH_PREFIXES = ("codex/nanolize-", "claude/nanolize-", "agy/nanolize-", "pi/nanolize-", "omp/nanolize-")
# The author is untrusted: no plugins or apps, so it never gets the owner's MCP tools (nanolize's
# own, which can read the original, or connectors such as mail); the owner's login and model stay.
DEFAULT_RUNNER = ["codex", "exec", "--json", "--disable", "plugins", "--disable", "apps", "--sandbox", "workspace-write",
                  "-c", 'approval_policy="never"', "--cd", "{worktree}", "-"]
# delivered_with_failures: repair stopped (see _repair_decision) and the delivered best
# candidate still fails retained checks; it is final and never resumable.
# paused (controller jobs only): the job waits for its owner, who held it or owes its controller
# an answer (see _pause). Like every terminal status no worker runs the job and only a resume
# starts one; unlike the others it has not ended, so it can still be cancelled.
# "draft_ready": the draft job of a pair saved the first implementation of every scope and stopped, which is
# all it does (nanolize.pair); its main job imports the candidate. It ended, and nothing resumes it.
TERMINAL = {"succeeded", "completed_with_gaps", "failed", "cancelled", "delivered_with_failures", "paused",
            "draft_ready"}
ENDED = TERMINAL - {"paused"}
SYSTEM_ENV = {
    "PATH",
    "HOME",
    "USERPROFILE",
    "SystemRoot",
    "WINDIR",
    "COMSPEC",
    "PATHEXT",
    "TEMP",
    "TMP",
    "TMPDIR",
    "LANG",
    "LC_ALL",
    "LC_CTYPE",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
    "http_proxy",
    "https_proxy",
    "no_proxy",
    "CODEX_HOME",
    "CUDA_VISIBLE_DEVICES",
    "NVIDIA_VISIBLE_DEVICES",
    "ROCR_VISIBLE_DEVICES",
    "HIP_VISIBLE_DEVICES",
    "SLURM_JOB_ID",
    "SLURM_STEP_ID",
    "SLURM_CPUS_PER_TASK",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NANOLIZE_CHECK_SANDBOX",  # the owner's word that this machine's checks run outside the sandbox (check_sandbox.SWITCH)
    "NANOLIZE_CODEX_DEFAULTS",  # the mark of an owner's process, under which Codex defaults are read (owner_process)
}
UNSAFE_ISSUES = FROZEN_INPUT_ISSUES | {
    "retained_source_missing",
    "public_contracts_changed",
    "scope_violations",
}
# The installation statuses that are no failure: every check passed, none is configured, or every one
# passed but those the owner excluded because they cannot be executed here (not_run, a gap of delivery).
INSTALLATION_NOT_FAILED = frozenset({"passed", "not_configured", "not_run"})


class IdempotencyConflict(ValueError):
    """An idempotency key was already bound to another selection (HTTP 409)."""


class SourceVersionChanged(ValueError):
    """The owner's fixed source no longer matches the reviewed version."""


class JobStopped(Exception):
    """The worker must stop now. Not a RuntimeError, so no step's error handler records it as
    that step's failure; it always reaches the worker."""


class JobCancelled(JobStopped):
    """The owner requested cancellation; never publish after this point."""


class OperationCancelled(JobStopped):
    """A background operation was cancelled, or its job stopped (see job_tools.background). Raised
    in that operation's own thread when it next starts or waits for a process; never in the worker's."""


class JobAlreadyTerminal(RuntimeError):
    """A worker started or continued after its job record became terminal; the record stays."""


class JobBudgetExceeded(JobStopped):
    """The immutable owner-configured job budget is exhausted."""


class TokenBudgetExceeded(JobBudgetExceeded):
    """The owner's token limit (max_total_tokens) is spent and nothing accepted can be delivered."""


class RejectedOutputLimit(JobBudgetExceeded):
    """Rejected author output used the last author attempt the owner allowed."""

    def __init__(self, message, reason):
        super().__init__(message)
        self.reason = reason


class CheckpointInvalid(ValueError):
    """A failure a resume would only repeat: sealed evidence, a checkpoint or frozen inputs.

    The job then ends with resume_available false and the subclass's public reason.
    """
    public_reason = "the saved checkpoint or its frozen evidence changed; start a new run."


class RuntimeIncompatible(CheckpointInvalid):
    """This nanolize runtime cannot continue the saved job (tool contract or legacy schema)."""
    public_reason = "this nanolize runtime cannot continue the saved job; start a new run."


class BaselineUnusable(CheckpointInvalid):
    """The frozen original baseline is no usable oracle; it is never recaptured.

    ``kind`` and ``concerns``, where the refusal knows them (_require_behavior_baseline): a code for
    the rule that refused and how many checks it is about, for an event that names no check."""
    public_reason = "the frozen original baseline is not a usable behavior oracle."
    kind = concerns = None


class RunnerArgvRefused(CheckpointInvalid):
    """The frozen owner runner argv exposes protected paths or names no executable; no resume can change it."""
    public_reason = ("the configured runner arguments expose protected paths or name no executable; fix them and "
                     "start a new run.")


class SubmissionRefused(ValueError):
    """A Submit of a selection is refused for how its review is configured or for what its
    manifest lacks (submission_refusals). Another selection may be accepted: which checks a
    selection retains decides two of the three reasons. Its text is one of that function's
    sentences: it names settings and capability kinds and never a path, so the review's page may
    show it to whoever pressed Submit, where any other ValueError is "Invalid selection" there."""


# What a refusal for a Python file that does not parse adds (_require_readable): the Python that read it.
PARSED_BY = (". A Python file is parsed by the Python that runs nanolize, here %d.%d: a file written for a newer "
             "Python does not parse under it although the original is sound. Run nanolize under that Python, or "
             "put the file into a capability of its own that the selection leaves out and nothing kept uses")


class SelectionUnreadable(ValueError):
    """A selection whose run uses a file of the original that could not be read or parsed
    (_require_readable). Its text names the files and says of each why the selection uses it:
    the owner's to read. ``public`` says the same without a path, for whoever pressed Submit on
    the review's page: how many files there are, which kept capabilities to leave out, and how
    many of the files no selection leaves out. Any other ValueError is "Invalid selection" there,
    which sends its reader to reload a review that a reload does not change."""

    def __init__(self, message, public):
        super().__init__(message)
        self.public = public


class CandidateChangedByChecks(CheckpointInvalid):
    """A candidate check or a verification run changed committed candidate files or HEAD."""
    public_reason = "a check changed committed candidate files, which a resume would repeat; start a new run."


class ProgressChanged(CheckpointInvalid):
    """A controller job's rewrite progress on disk is not the progress its last checkpoint sealed
    (job_tools.ledger.check_progress). Unlike other changed evidence a resume heals it: recovery
    puts the sealed progress back, so the job stays resumable."""
    public_reason = "the job's progress changed outside its steps; resume it to return to its last checkpoint."


class ResumeUnavailable(ValueError):
    """The job record does not offer a resume (its outcome is final)."""


# What a job says whose worker was stopped during its freeze (its machine restarted, its session or
# allocation ended, a kill): its record's error, which the status and the run page show, and the refusal
# of a resume. A job has no checkpoint before its contract is sealed. A wait that a job entered by itself
# between two freeze steps goes on from there (a hold, a pause); a worker stopped inside a step leaves
# nothing to go on from, and the record names where it was stopped (``interrupted``: "freeze").
FREEZE_INTERRUPTED = ("Interrupted during the freeze: the job's worker stopped before the contract was sealed. "
                      "An interrupted freeze cannot be resumed (the job has no checkpoint yet); start a new job.")


class FreezeInterrupted(ResumeUnavailable):
    """The job was interrupted during its freeze (FREEZE_INTERRUPTED): no resume continues it."""


class AwaitingAnswer(ValueError):
    """A resume before the owner answered the controller's question (not final: answer, then resume)."""


class RuntimeMismatch(ValueError):
    """The job runs on other nanolize code; a session on that version can resume it, and its owner
    can take it onto this code where both run by one operation contract (resume's adopt_runtime)."""


class AuthoringRepositoryChanged(ValueError):
    """The author's independent Git repository gained history, references, remotes or links."""


class JobHeld(RuntimeError):
    """The owner held the job between two steps (see job_runner.hold); resumable. A controller
    job is then paused (see _worker); a fixed job keeps its record: failed with a resume offer."""


class ResourceTrackingFailed(RuntimeError):
    """A job worker's watchdog could not track the job's processes, WATCHDOG_FAILURE_LIMIT times in
    a row: the worker's stop, which its signal raises in the main thread wherever that is (_worker)."""


# The stops of a job's worker, wherever its main thread is when one is raised (its signal raises a JobStopped or its
# watchdog's ResourceTrackingFailed there, a hold and a terminal record end it between or during steps). A step that
# takes a RuntimeError of its own for a failure it goes on from lets these pass, or the stop would be lost.
# And a prompt catalog that cannot be used (prompts.PromptCatalogError, a ValueError): the texts a job's agents are
# told are the installation's, so such a fault is no failure of the step that needed a text, wherever it is
# raised. It ends the job with the stop text of its own (_worker). Before, the step that designs tests recorded
# it as a design that stopped and went on with its leaves as gaps, and others took it for a number they lacked.
WORKER_STOPS = (JobStopped, JobAlreadyTerminal, JobHeld, ResourceTrackingFailed, prompts.PromptCatalogError)


# Said where a job pauses for its owner's answer: two reported jobs stood for an hour before anyone saw that they waited.
RUNNER_DEADLINE = "NANOLIZE_RUNNER_DEADLINE"  # in an author process's environment: when it will be stopped
UNATTENDED_HINT = (" The job pauses because its controller_policy says owner_attends true (a job saved before that "
                   "setting existed is attended too). A job started without the setting never pauses for its owner: "
                   "it puts its questions on record and goes on from the evidence there is.")


class AwaitingOwner(JobHeld):
    """The controller asked the owner a question and waits for the answer (resumable once answered)."""


class AwaitingAuthorization(AwaitingOwner):
    """The controller asked the owner to authorize a revision and waits for it (resumable once authorized)."""


class ScopeFailures(JobHeld):
    """A controller job's scope baseline (job_tools.freeze._scope_baseline) found, in one run, more
    new findings than a job goes on with by itself (scope_baseline.LIMIT): so many checks of kept
    capabilities need something of a removed one that the selection is probably cut wrong, and no
    author is paid before its owner has seen it.

    The job pauses in its freeze with everything kept (waits_for scope_failures). Its owner corrects
    the selection in a new run (a dependency, a file moved to a kept capability or carried), or
    resumes this one: the freeze goes on after the steps it ran, and the findings stay on record
    (scope-baseline.json). What a resumed job does with them is what any job does with its record,
    and ``public_text``, what the paused record says in counts and capability ids, says it in
    one of two ways:

    - The tree attributes its failing checks to the scope (``files`` and ``unread`` both 0). The
      ``findings`` are then the ``checks``: those that newly fail in the tree for the scope, and
      ``capabilities`` names what they miss. A check that a candidate then fails only as the
      tree shows it failing (scope_baseline.explains) is set aside by that comparison, never
      sent to an author, and a gap of the delivery. One that a candidate fails in another way
      stays its author's, and one that a candidate passes is no gap.
    - The tree holds kept files that cannot be imported in it, or may not be: ``files`` still
      import removed code where they are imported, ``unread`` could not be read. Both numbers
      are the tree's, and neither is a finding. The ``findings`` are the ``checks`` here too:
      those that newly fail in the tree, twice, and pass on the unchanged original. Such a tree
      says nothing check by check: it attributes no check, the ``checks`` that newly fail in it
      stay their authors' to make pass, and no comparison sets one of them aside."""

    def __init__(self, findings, checks, capabilities=None, files=0, unread=0):
        from .scope_baseline import LIMIT, RECORD
        correct = ("Either cancel this job and start one with a corrected selection (keep the capability, declare the "
                   "dependency, move the file to a kept capability or carry it), or resume this one (nanolize "
                   "job-resume): it goes on with what it found. ")
        if files or unread:
            held = " and ".join(part for part in (
                f"{files} kept files that still import removed code where they are imported, so that none can be "
                "imported there" if files else "",
                f"{unread} kept files that could not be read for what they import, so that none is known to be "
                "importable there" if unread else "") if part)
            self.public_text = (
                f"The scope baseline found {findings} new scope failures in one run, more than the {LIMIT} a job goes "
                f"on with by itself: {checks} checks of kept capabilities newly fail on the original once what the "
                "selection removes is taken out, and pass on it unchanged"
                + (" (what their output names as missing belongs to " + capabilities + ")" if capabilities else "")
                + ". Its tree holds " + held + ". Such a tree says nothing check by check: these checks are "
                "attributed to nothing. This job called no author since. The job's " + RECORD + " names the kept files that still import "
                "removed code" + (", names those that could not be read, each with why it was not" if unread else "")
                + ", and names the places in kept code that use a removed name and the checks. " + correct
                + "While its tree holds such a file, the tree attributes no check to the scope, and each check stays "
                "its author's to make pass.")
        else:
            self.public_text = (
                f"The scope baseline found {findings} new scope failures in one run ({checks} checks of kept "
                "capabilities fail on the original once what the selection removes is taken out"
                + (", for what belongs to " + capabilities if capabilities else "")
                + f"), more than the {LIMIT} a job goes on with by itself. This job called no author since. The job's "
                + RECORD + " names each check with the file or module its output names as missing, where it names one, "
                "and the removed capability that has it. " + correct
                + "A check that a candidate then fails only as the scope baseline shows it failing is never sent to an "
                "author, and a delivery carries it as a gap; one that a candidate fails in another way stays its "
                "author's to make pass.")
        super().__init__(self.public_text)


class ControllerUnanswered(RuntimeError):
    """A controller job reached a stop its agent may override (strategies.Stop(overridable=True)) that
    would end it for good (``stop``, a CheckpointInvalid: an original baseline that is no usable oracle,
    a comparison that saw frozen inputs change), and the agent did not choose: it gave no usable answer,
    or this session asks it no more (strategies.controller._unanswered). Not final: the job waits for
    its owner (waits_for controller_unavailable), also before its first checkpoint, and a resume asks
    the agent again. The stop's own message, which may name checks, stays in the private failure.json."""

    def __init__(self, stop, asked=True):
        """``asked`` false: the stop came where no round is held by rule (before the first full
        comparison, or in a pair's draft job: strategies.controller.MAINLINE), so there was no agent
        to answer and only the owner can lift it."""
        super().__init__(("The controller's agent did not answer at a stop it may override: " if asked else
                          "A stop came where no controller round is held, so the job waits for its owner: ")
                         + str(stop))
        self.stop = stop
        reason = ("the original baseline is no usable behavior oracle" if isinstance(stop, BaselineUnusable)
                  else "a comparison saw frozen inputs change, so it is no evidence to deliver on")
        self.public_text = (
            "The controller's agent did not answer at a stop it may override (" + reason + "), so "
            "the job waits for its owner instead of ending. Its candidates and evidence are kept: "
            "resume it (nanolize job-resume) and the agent is asked again." if asked else
            "The job stopped before its first comparison (" + reason + "), where no controller round is held, "
            "so it waits for its owner instead of ending. What it has made so far is kept: resume it "
            "(nanolize job-resume) once the cause is gone, and it takes the step again.")


class OwnerStopped(ValueError):
    """A public visitor's resume of a job its owner held or cancelled (OWNER_STOP): the owner's stop
    stands until the owner resumes the job. A visitor's own cancel records nothing."""


# The codes of the events by which a record says that its owner has the job in hand (the run skill tells a
# host to go by them, since the status of such a job may be paused, running or failed): the owner asked the job
# to hold (hold), and the owner runs its tools by hand (job_debug._manual). The event with which a hold takes
# effect carries the hold's code again (_worker, job_debug._held): a hold asked after a resume and before its
# worker's first event stands before that event, and whoever goes by the latest coded event and by no worker
# started since would take the job its owner just held for nobody's.
OWNER_HOLD_REQUESTED, OWNER_BY_HAND = "owner_hold_requested", "owner_by_hand"
HELD_SAID = "Held by the owner between two steps; resume the job to continue."  # of a hold that took effect
OWNER_STOP = "owner-stop.json"  # in a job directory: the owner held or cancelled the job (see ExecutionController)


class ChecksUnrunnable(RuntimeError):
    """Checks of the job cannot be executed where its checks run: they need a GPU, no compute node
    is used and this machine has none. Found as the job's freeze starts, before anything is created
    or spent. The job waits for its owner, who excludes them or runs the job where a GPU is."""


class RunnerOutputRejected(RuntimeError):
    """Repeated rejected author output paused an unbounded job; resume after fixing the runner."""

    def __init__(self, message, reason=None):
        super().__init__(message)
        self.reason = reason


class RunnerTrialFailed(RuntimeError):
    """A runner did not pass the trial call a job makes as its first step (runner_trial). Nothing
    was prepared before it, so the job waits for its owner: a resume makes the trial again.
    ``reasons``: why each failing runner did not pass (runner_trial.REASONS)."""

    def __init__(self, message, reasons=()):
        super().__init__(message)
        self.reasons = tuple(reasons)


class RunnerUnconfined(RunnerTrialFailed):
    """The Codex on this machine does not keep a job's sessions out of the job's state or does
    not take the options they are started with, or the proof of it could not be made
    (codex_boundary.at_job_start, a job's first step). The job waits for its owner as after a
    failed trial: a resume makes the proof again. ``reasons``: what the proof found
    (codex_boundary.REASONS). ``closed``: where no command ran because the session's own program is
    closed to it, the kinds of place that close it (codex_boundary.CLOSED), which the pause names."""

    def __init__(self, message, reasons=(), closed=()):
        super().__init__(message, reasons)
        self.closed = tuple(closed)


# Rejected author output (nothing produced, forbidden paths, integration refusal,
# commits in the authoring repository) counts as an attempt. Owner-bounded jobs
# stop at max_attempts; jobs without an attempt limit pause after this many
# consecutive rejections instead of looping on a broken runner until the time
# budget expires. The count is saved with the job, so a resume allows one more
# attempt before pausing again unless an attempt is accepted. The first save refused
# again for the same reason on drafts no author call of the job has touched since is
# the same rejected output and is not counted; a further one is, and so is every
# refused restore or merge (job_tools.authoring.refuse).
MAX_CONSECUTIVE_REJECTIONS = 3
# A runner that could not run at all pauses the job at once, with what it said: its account's
# usage or rate limit, or the model service refusing or failing the session (authentication,
# an overloaded or failing service). Nothing was generated, so nothing was rejected, the call
# is no call of the owner's limit, and retrying only spends time until that has passed.
# _RUNNER_LIMIT is what an error event of the runner says; _RUNNER_SAID how the last line of a
# runner that prints text begins (an author's own sentence about a rate limit does not).
_RUNNER_LIMIT = re.compile(r"usage limit|rate limit|too many requests|insufficient[_ ]quota|quota exceeded"
                           r"|failed to authenticate|authentication[_ ]error|authentication required|invalid api key|unauthorized|overloaded"
                           r"|oauth2:\s*token expired|refresh token is not set"
                           r"|resource[_ ]exhausted|deadline[_ ]exceeded"
                           r"|service unavailable|API Error: (?:401|403|429|5\d\d)\b"
                           r"|unexpected status (?:401|403|429|5\d\d)\b", re.I)
_RUNNER_SAID = re.compile(r"(?:error:\s*)?(?:api error: (?:401|403|429|5\d\d)\b|failed to authenticate|invalid api key"
                          r"|(?:claude(?: ai)? )?(?:usage|rate) limit (?:reached|exceeded)"
                          r"|you(?: have|'ve|\u2019ve) hit your (?:usage |rate )?limit|too many requests"
                          r"|insufficient[_ ]quota|quota exceeded)", re.I)
# Behavior-repair rounds in a row without fewer failing tests before repair stops and
# the best candidate is delivered with its unresolved failures. An explicit
# max_attempts and the time budget stop repair the same way; cancellation stops the job.
STALL_ROUNDS = 3
MAX_UNRESOLVED_TESTS = 200  # Tests listed in the owner's unresolved-failures.json.
MAX_PROBLEM_LENGTH = 300
WATCHDOG_TICK = 0.2  # Cancellation and deadline checks: one stat per tick.
WATCHDOG_SCAN_INTERVAL = 1.0  # /proc descendant scan; children.json is rewritten only on change.
WATCHDOG_FAILURE_LIMIT = 10  # Consecutive failed scans/writes before the job is stopped.
# Persisted active run time lost to a SIGKILL is at most this. The same file is the worker's heartbeat
# for a reader on another machine (execution_backends.heartbeat), whose patience is counted in these periods.
BUDGET_HEARTBEAT_INTERVAL = WORKER_HEARTBEAT
# Status readers and cancellation wait at most this long for a job record lock, so
# a stopped holder (a suspended Slurm job, a stuck network filesystem) cannot hang them.
RECORD_LOCK_TIMEOUT = 30.0
# A resume waits this long for a worker that settled its record (or took the owner's hold) to exit.
WORKER_EXIT_WAIT = 30.0


def _operation_digest():
    # Lazy import avoids a catalog -> MCP -> execution import cycle.
    from .operations import operation_contract_digest
    return operation_contract_digest()


# The time limits a job gets when its owner names none, by the original's measured size (source and
# configuration tokens below the first value): the whole job, and one author call. Two hours fit a
# small library; a repository of several hundred thousand tokens took eleven to twenty.
BUDGET_TIERS = ((50_000, 4 * 3600, 3600), (200_000, 12 * 3600, 2 * 3600),
                (500_000, 24 * 3600, 3 * 3600), (None, 48 * 3600, 4 * 3600))


def default_budgets(total_tokens):
    """``{"job_timeout", "runner_timeout"}`` in seconds for an original of ``total_tokens`` (BUDGET_TIERS)."""
    for below, job, runner in BUDGET_TIERS:
        if below is None or total_tokens < below:
            return {"job_timeout": float(job), "runner_timeout": float(runner)}


def budget_note(total_tokens, job_timeout, runner_timeout):
    """The one line a review page shows before a job is submitted: the time limits this job gets
    and whether they are the default for an original of its size (BUDGET_TIERS) or the owner's."""
    def hours(seconds):
        if seconds < 60:
            return str(round(seconds)) + " s"
        whole, minutes = divmod(round(seconds / 60), 60)
        return (str(whole) + " h" if whole else "") + (" " if whole and minutes else "") + (str(minutes) + " min" if minutes or not whole else "")
    sized = default_budgets(total_tokens)
    limits = "the job " + hours(job_timeout) + ", one author call " + hours(runner_timeout)
    size = "an original of " + format(total_tokens, ",") + " tokens"
    if (job_timeout, runner_timeout) == (sized["job_timeout"], sized["runner_timeout"]):
        return "Time limits: " + limits + " (the default for " + size + "; --job-timeout and --runner-timeout set others)."
    return ("Time limits: " + limits + " (set by the owner; the default for " + size + " is "
            + hours(sized["job_timeout"]) + " and " + hours(sized["runner_timeout"]) + ").")


def checks_place(where, settings=None):
    """One public sentence on where a job's checks run and why (``where``: check_executor.resolved),
    for the run page's events. Paths are left out: a public record names none.

    A job whose owner set this machine says so too: before, such a job said nowhere in its events
    where its checks run, while a job on a node and a pair did.

    None when the job is kept here by a rule that is about how it was started and not about what
    it found or was told (a job under the temporary directory, a process that keeps every check
    local). Such a job's record is the same however it was started, as a fixed job's record has
    to be."""
    from . import check_executor
    reason = str(where.get("reason") or "configured")
    if where.get("kind") != "slurm" and (reason == check_executor.ENVIRONMENT + "=local"
                                         or reason.startswith("kept under the temporary directory")):
        return None
    if where.get("kind") != "slurm" and reason == "configured":
        return "The job's checks run on this machine: the check executor is set to this machine (kind local)."
    if where.get("kind") == "slurm":
        partition, apart = (settings or {}).get("partition"), (settings or {}).get("gpu_partition")
        # The owner's installation checks and preparation recipes run on this machine wherever the other
        # checks run (check_executor.unrunnable_kinds): said here, since "the job's checks" reads as all of them.
        # So is the one kind of batch that goes to another partition, where the owner named one for it.
        return ("The job's checks run on a compute node (Slurm" + (", partition " + partition if partition else "")
                + ")." + (" A performance measurement of benchmark files of device gpu goes to partition " + apart + "."
                          if isinstance(apart, str) and apart else "")
                + " Installation checks and preparation recipes run on this machine.")
    return "The job's checks run on this machine: " + public_reason(where.get("reason")).rstrip(".") + "."


def no_installation_said():
    """What a review says in its receipt when it starts where its owner configured no installation
    check (``submit_warnings``: no Submit is refused for it, so it is no refusal). The consequence
    is the acceptance's own (job_tools.acceptance.caps: the gap installation_not_passed with the
    reason not_configured, which nothing the job does closes), so nobody learns it only from a
    result."""
    return ("No installation check is configured: a job of this review can end at best completed_with_gaps, with the "
            "gap installation_not_passed (not_configured). Add installation_checks (the steps that install the project "
            "and load what the edition writes; try them on the original with the trial of the checks, "
            "capture_capability_baseline's trial) before Submit, or "
            "submit knowing this.")


def local_pair_said(here):
    """What the first event of each job of a local pair says of the pair (``here``: what both pair
    records carry of it, pair.PLACE and pair.PROCESSES), and the event's codes beside
    ``pair_started``: (sentences, codes). Said first and on the record every reader of the run
    has, because the evidence of such a run is not a cluster pair's: the gates of the main job's
    freeze ran on the machine the draft job's sessions and checks used."""
    from . import pair
    isolated = here[pair.PROCESSES] == pair.ISOLATED
    said = ("Both jobs run on this machine (a local pair: none of the scheduler's commands sbatch, squeue, scancel, "
            "sinfo is on this server's PATH, so the main job's checks have no compute node; a cluster's machine "
            "whose server does not find them reads the same). The main job's gates (its baseline, its knockouts, "
            "the trials of designed tests, its measurements) run beside the draft job's sessions and checks, and "
            "nothing takes turns: what a gate "
            "loses to time or to instability meanwhile is listed in the result (pair.beside_draft). "
            + ("Every session of both jobs runs in a process space of its own and sees no process of the other job "
               "(processes: isolated)." if isolated else
               "This machine gives a session no process space of its own, so every session of both jobs is told in "
               "its prompt not to look at or signal processes it did not start (processes: by_instruction); the "
               "result says what their commands did (pair.session_commands).")
            + " The draft job runs at lower processor priority and runs no check that declares GPUs."
            + "".join(" " + warned for warned in here.get(pair.WARNINGS) or []))
    return said, ["local_pair", "processes_isolated" if isolated else "processes_by_instruction"]


def _unselected_gpu_checks(config, planned):
    """The names of the manifest's checks that declare GPUs and that the selection ``planned`` retires
    with their capabilities, sorted: what a job's configuration keeps as
    check_executor.UNSELECTED. [] for every selection that retires no such check, so that a job
    without one has the configuration it always had."""
    retired = {check.get("name") for check in (planned.get("checks") or {}).get("retired") or [] if isinstance(check, dict)}
    return sorted(check["name"] for check in (config.get("manifest") or {}).get("checks") or []
                  if isinstance(check, dict) and check.get("gpus") and check.get("name") in retired)


def public_reason(reason):
    """Why a job's checks run where they do (check_executor's reason), as a public record may say
    it: without a path. The two reasons that end with a path keep their words alone; any other
    absolute path is replaced."""
    reason = str(reason or "configured")[:300]
    for words in ("kept under the temporary directory: ", "not on a filesystem a compute node can see: "):
        if words in reason:  # also behind the words a job that asked for a node puts in front
            return reason[:reason.index(words) + len(words)] + "<path>"
    # Anything else that may be a path goes with the rest of its line: where a path ends cannot be
    # told (it may hold spaces, brackets, commas), and nothing of one stays in a public record. The
    # next line (a scheduler's second message) is read on its own.
    lines = []
    for line in reason.split("\n"):
        found = next((found for found in re.finditer(r"\S+", line) if _path_like(found.group(0))), None)
        lines.append(line if found is None else line[:found.start()] + "<path>")
    return "\n".join(lines)


def _path_like(token):
    """Whether a run of characters without a space may be a filesystem path, or the start of one:
    it starts at a home or a variable ("~x/", "$HOME/"), holds two slashes, or holds a slash that
    begins a name behind something that is no plain word ("/tmp", "'/x':", "-D/x", "=/x"). One
    slash between two words ("I/O", "read/write") is none, nor is a slash that begins no name
    ("a / b", "+/-5")."""
    slashes = [index for index, char in enumerate(token) if char == "/"]
    names = [index for index in slashes if index + 1 < len(token) and (token[index + 1].isalnum() or token[index + 1] in "._~")]
    if not names:
        return False
    before = token[names[0] - 1] if names[0] else ""
    return (token[0] in "~$" or len(slashes) > 1 or not (before.isascii() and before.isalnum()))


def checks_moved(job_dir):
    """What check_executor.in_freeze is told when a job in its freeze moved its checks to this
    machine by itself: one public event (code ``checks_moved_here``). Why the node could not be
    used is said as a public record may say it (public_reason): without a path, and so without
    the batch's folder, whose name differs from run to run. Where the job keeps a number of
    checks at once from a batch that had to be halved for its memory on a node, the event says
    that no more run at once here (check_executor.FEWER, which the move takes along)."""
    def moved(state, error):
        from . import check_executor
        kept = state.get(check_executor.FEWER) if isinstance(state, dict) else None
        bounds = [(one if kept[kind] == 1 else many) % kept[kind] for kind, one, many in (
                      ("checks", "%d of its checks runs", "%d of its checks run"),
                      ("knockouts", "%d leaf is knocked out", "%d leaves are knocked out"))
                  if isinstance(kept, dict) and type(kept.get(kind)) is int and kept[kind] > 0]
        _event(job_dir, "baseline", "The compute node this job's checks ran on could not be used ("
               + _closed(public_reason(str(error))) + "). The job's contract is not sealed yet, so nothing could pause it, "
               "and its owner left the place of its checks to nanolize (check_executor auto): the job cancelled "
               "what it had with the scheduler, moved its checks to this machine by itself and begins the capture "
               "of the baseline again here, so the baseline holds nothing a node observed. Its "
               "check-executor.json keeps the move (moved_from)."
               + (" No more than " + " and no more than ".join(bounds) + " at once here: a batch of the job that the "
                  "scheduler had ended for its memory answered when it was sent once more with that number, which the "
                  "same file keeps (fewer_at_once)." if bounds else ""), event_codes=["checks_moved_here"])
    return moved


def batch_events(job_dir):
    """What check_executor.told is given for the job in ``job_dir``: one public event for each thing a
    batch of its checks that waits in the scheduler's queue says of it. Codes ``batch_queued`` (which
    batch, how many checks, what it asked the scheduler for, how long it may wait), ``batch_started``
    (about how long after its submission it was seen started: what the job saw by asking the
    scheduler every other second, not the scheduler's own figure), ``batch_waits_long`` (it has
    waited longer than queue_timeout, and why that does not end its wait: a batch after the probe
    may wait up to ten times as long) and ``batch_sent_again`` (a batch that had asked by an
    expectation ran out of the time it was given, which the event names where the job knows it,
    and is sent once more, for the most it may take). ``batch_halved_for_memory``: the scheduler
    ended a batch because its processes held more memory than it had asked for, and the batch is
    sent once more with half the checks at once and the same memory; the event names the memory
    and both numbers of checks at once, so that whoever reads the record sees that the batch ran
    twice and why, and says, the one time it is said, that the job's later batches of that kind
    go out with no more than the halved number where that request answers
    (check_executor.FEWER). And of a submission the scheduler did not
    answer, during which the job sends nothing else for minutes: ``batch_unanswered`` (what the
    command said, and the name the scheduler is asked for and for how long), then
    ``batch_found`` (the scheduler's job of that name is the batch, and the job goes on with it;
    or, in other words and naming no scheduler job, the scheduler showed no single job of the
    name and the batch's answer was in its folder: the batch ran, and its result is read)
    or ``batch_resubmitted`` (the scheduler has no such job: the name was cancelled and the batch
    goes out again under another, as which submission of how many). ``batch_client_failed``: the
    scheduler's client failed before it asked the scheduler anything (it could not read the
    cluster's configuration), so nothing was sent and the same command is started again, after
    how long and as which attempt of how many. And ``batch_gpus_not_had``: a
    batch of checks that declare GPUs got none (the scheduler refused it, or did not start it
    within the time it may wait in the queue), its checks are recorded as not run and the job
    goes on; the event says what the batch asked for and which check declares the most, by its
    number in the job's record (_check_number), and what such a check then counts as: for the
    checks of a baseline or a comparison, for a run of the owner's delivery checks, for a matrix.

    Before, a job whose batch waited said nothing: its record stayed "running" in the phase of the
    step that sent the batch, for as long as the queue took. The events leave the record in the
    status and phase it has, and name the scheduler's job, so its owner can ask the scheduler about
    it; nothing in them is a path. The record of a job whose worker has not said yet that it runs
    (the probe is its first step) stays queued. Any other record that does not run (a pause, a
    cancel, the job's end) is left as it is, and one that cannot be read or written stops no batch."""
    from . import check_executor

    def batch(facts):
        count = str(facts["checks"]) + (" check" if facts["checks"] == 1 else " checks")
        return {"probe": "the probe (an empty batch that settles where the job's checks run)",
                "knockouts": "the knockout matrix of " + count,
                "measure": "a performance measurement"}.get(facts["function"], "a batch of " + count)

    def seconds(value):
        return str(int(value)) + " s"

    def without_gpus(facts):
        """What is said of a batch that needs GPUs and got none, which the job goes on without."""
        count = str(facts["checks"]) + (" check that declares" if facts["checks"] == 1 else " checks that declare") + " GPUs"
        gpus = facts.get("gpus") or 0
        asked = "asked the scheduler for " + str(gpus) + (" GPU" if gpus == 1 else " GPUs") + " on one node" + (
            " in partition " + facts["partition"] if facts.get("partition") else "")
        waited = facts.get("cause") == check_executor.QUEUE_LIMIT
        why = ("did not start within the time it may wait in the queue" if waited else "was refused by the scheduler")
        said = " (" + _closed(public_reason(facts["said"])) + ")" if facts.get("said") else ""
        matrix, owners = facts.get("function") == "knockouts", facts.get("function") == "run_each"
        most = ""
        if isinstance(facts.get("check"), str):
            try:
                config = _read(Path(job_dir) / "config.json")
            except (OSError, ValueError):
                config = None
            number = _check_number(facts["check"], {**(config if isinstance(config, dict) else {}), "job_dir": str(job_dir)})
            most = (" The check that declares the most is "
                    + (number or UNNUMBERED)
                    + " (\"gpus\": " + str(facts.get("declared")) + ").")
        return (("The knockout matrix, with " + count + ", " if matrix else "A batch of " + count + " ") + asked
                + " and " + why + said + ". "
                + ("Those checks are not knocked out: the matrix is sent again without them, and their pairs are "
                   "not assessed (" + check_executor.NO_GPU + ")." if matrix else
                   # A run of the owner's checks: the delivery checks, or an original test file of the replay.
                   ("That check is" if facts["checks"] == 1 else "Those checks are") + " recorded as not run ("
                   + check_executor.NO_GPU + "), and the run of the owner's checks goes on with the others. A "
                   "check that did not run neither passes nor fails: nothing is repaired for it, and a delivery "
                   "lists a delivery check among them as not run, a gap that no tool of the job closes." if owners else
                   ("That check is" if facts["checks"] == 1 else "Those checks are") + " recorded as not run ("
                   + check_executor.NO_GPU + "), and the job goes on with its other checks. A check that did not "
                   "run on the original is missing evidence: no candidate is judged by it, and the delivery lists "
                   "it as a gap. One that did not run on a candidate is unverified, a gap too. A capability whose "
                   "only tests did not run has no valid test.") + most
                # What the next such batch waits: the vain waits of one launch add up to what one batch may wait.
                + (" In this launch the job's batches that need GPUs have now waited " + seconds(facts["waited"])
                   + " for none, of the " + seconds(facts["allowance"]) + " that all of them together may wait (ten "
                   "times queue_timeout); the next one waits " + seconds(facts["next"]) + " at most. A batch that "
                   "gets its GPUs gives them the whole time again, and so does a resume."
                   if waited and all(type(facts.get(key)) in (int, float) for key in ("waited", "allowance", "next"))
                   else ""))

    def tell(state, **facts):
        what = batch(facts)
        job = "scheduler job " + str(facts.get("job"))
        if state == "gpus_not_had":
            message = without_gpus(facts)
        elif state == "rerun_after_signal":
            # One run of a job of a local pair, here (check_executor.twice_if_stopped): no batch.
            try:
                config = _read(Path(job_dir) / "config.json")
            except (OSError, ValueError):
                config = None
            number = _check_number(facts["check"], {**(config if isinstance(config, dict) else {}), "job_dir": str(job_dir)})
            message = ("A run of this job (" + (number or UNNUMBERED) + ") ended with status " + str(facts.get("status"))
                       + ", as a process that signal " + str(facts["signal"]) + " stopped does, and is started once "
                       "more before it counts: both jobs of this local pair run on this machine, and a process of "
                       "the other job may have stopped it. What the second run gives is its result, marked as a "
                       "second run, a second such end too.")
        elif state == "sent_again":
            # What it was given, not what it claimed: a batch that asked by a guess runs for what its allocation has.
            message = (what[0].upper() + what[1:]
                       + (" ran out of the " + str(facts["had"]) + " minutes it was given to run in."
                          if facts.get("had") is not None else
                          " ran in a scheduler job that had run earlier batches, and was not done when that job's "
                          "time was over.")
                       + " It had asked by what its checks were expected to take, not for the most they may take: it "
                       "is sent once more, for the most (" + str(facts["most"]) + " minutes), and waits in the queue "
                       "again.")
        elif state == "halved":
            # A batch the scheduler ended for its memory (check_executor.SlurmExecutor._with_fewer): one more request.
            # What the job keeps of it where that request answers (check_executor.FEWER) is said here and nowhere
            # else: the later batches of that kind go out with the lower number and no event.
            later = "knockout matrices" if facts.get("function") == "knockouts" else "batches of checks"
            message = (what[0].upper() + what[1:] + " was ended by the scheduler for its memory: its processes held more "
                       "than " + ("the " + str(facts["memory_mb"]) + " MB" if facts.get("memory_mb") else "what")
                       + " it had asked for, with " + str(facts["at_once"]) + " checks at once. Nothing of it is kept. "
                       "It is sent once more with half of them at once (" + str(facts["fewer"]) + ") and the same "
                       "memory, and waits in the queue again. Where that request answers, the job's later " + later
                       + " go out with no more than " + str(facts["fewer"]) + " at once from the start, and no event "
                       "says so again. That is the one time for a batch: where that request is ended for its memory "
                       "too, the job stops and says both numbers and what to change (more memory for a batch, or fewer "
                       "checks at once in as much memory).")
        elif state == "queued":
            asked = [str(facts["minutes"]) + " minutes", str(facts["cpus"]) + (" CPU" if facts["cpus"] == 1 else " CPUs"),
                     str(facts["memory_mb"]) + " MB of memory",
                     *([str(facts["gpus"]) + (" GPU" if facts["gpus"] == 1 else " GPUs")] if facts["gpus"] else [])]
            message = (what[0].upper() + what[1:] + " waits for a compute node as " + job + ". It asked for "
                       + ", ".join(asked[:-1]) + " and " + asked[-1]
                       + (" in partition " + facts["partition"] if facts.get("partition") else "")
                       + ", and may wait " + seconds(facts["waits"]) + " in the queue.")
        elif state == "unanswered":
            message = ("The submission of " + what + " got no answer from the scheduler (" + _closed(public_reason(facts["said"]))
                       + "). The scheduler may have taken it all the same: the job asks it for a job named "
                       + facts["name"] + " for " + seconds(facts["seconds"]) + ", and for up to "
                       + seconds(facts["silence"]) + " longer while the scheduler does not answer that question, and "
                       "sends nothing else meanwhile"
                       + (" (this was submission " + str(facts["submission"]) + " of " + str(facts["submissions"]) + ")"
                          if facts["submission"] > 1 else "") + ".")
        elif state == "found" and facts.get("job") is None:
            # The node's answer lies in the batch's folder, and the scheduler did not show the job (it was
            # silent, or has dropped a job that ended): the batch ran, and its result is read.
            message = (what[0].upper() + what[1:] + " whose submission got no answer ran all the same: its answer is "
                       "there, about " + seconds(facts["waited"]) + " after the scheduler was first asked for a job named "
                       + facts["name"] + " and showed no single job of that name. The job reads the result and cancels "
                       "that name, so that nothing of the batch stays with the scheduler.")
        elif state == "found":
            message = (job[0].upper() + job[1:] + " is " + what + " whose submission got no answer: the scheduler "
                       "shows it under the batch's name, " + facts["name"] + ", about " + seconds(facts["waited"])
                       + " after it was first asked. The job goes on with it as after a submission that answered.")
        elif state == "resubmitted":
            message = ("The scheduler has no job named " + facts["name"] + ": the submission of " + what + " that got "
                       "no answer was not taken. The job cancelled that name and submits the batch again under "
                       "another in " + seconds(facts["after"]) + " (submission " + str(facts["submission"]) + " of "
                       + str(facts["submissions"]) + ").")
        elif state == "client_failed":
            # Nothing was sent: no batch to look for, and the same command is started again.
            asked = ("The submission of " + what if facts.get("function") else
                     "A question to the scheduler (" + str(facts.get("question")) + ", as the job settles where its checks run)")
            message = (asked + " was not sent: the scheduler's client on this machine failed before it asked the "
                       "scheduler anything (" + _closed(public_reason(facts["said"])) + "). The scheduler took nothing "
                       "and refused nothing, so the same command is started again in " + seconds(facts["after"])
                       + " (attempt " + str(facts["attempt"]) + " of " + str(facts["attempts"]) + "), and the job "
                       "sends nothing else meanwhile.")
        elif state == "waits":
            message = (job[0].upper() + job[1:] + " (" + what + ") has waited about " + seconds(facts["waited"])
                       + " in the queue, longer than queue_timeout (" + seconds(facts["queue_timeout"]) + "). That is by "
                       "design: queue_timeout bounds the wait of the job's first batch, the probe, and a later batch "
                       "may wait up to ten times as long; this one may wait " + seconds(facts["waits"]) + ". The job "
                       "does nothing else meanwhile.")
        else:
            message = (job[0].upper() + job[1:] + " (" + what + ") was seen started on a compute node about "
                       + seconds(facts["waited"]) + " after it was submitted.")
        code = {"queued": "batch_queued", "waits": "batch_waits_long", "sent_again": "batch_sent_again",
                "halved": "batch_halved_for_memory", "unanswered": "batch_unanswered", "found": "batch_found",
                "resubmitted": "batch_resubmitted", "client_failed": "batch_client_failed",
                "gpus_not_had": "batch_gpus_not_had",
                "rerun_after_signal": "check_rerun_after_signal"}.get(state, "batch_started")

        def change(record):
            if record.get("status") not in {"running", "queued"}:
                return None
            return _with_event(dict(record), record.get("phase") or "queued", message, record["status"], event_codes=[code])
        try:
            _update_public(job_dir, change)
        except (OSError, ValueError):
            pass
    return tell


def _node_lost_in_freeze(error, config):
    """What a job is told that failed in its freeze because its compute node could not be used:
    why (without a path), why its checks were not moved to this machine (check_executor.fall_back
    says it on the error; a job that names slurm is never moved), what the next job does
    about it, and how that job is started (AGAIN_FROM_A_REVIEW): "start it again" named no step,
    and the one a host tries first, a second Submit of the review, returns the job that failed.
    Never raises: it is asked while the job's stop is recorded."""
    from . import check_executor
    # A batch that ran out of its time is no scheduler that cannot run one: the same request runs out again.
    # (Not of the request that was sent once more after the scheduler had ended the batch for its memory: the
    # setting those words advise, auto, does not move such a job. _lost_in_freeze says what helps there.)
    short = RAN_OUT_IN_FREEZE if (getattr(error, "cause", None) == check_executor.RAN_OUT
                                  and not check_executor.for_memory(error)) else ""
    return _lost_in_freeze(error, config, check_executor) + short + AGAIN_FROM_A_REVIEW


# How a job is started again that failed in its freeze, which nothing continues: said after why it failed.
# The submission that is answered with the job that failed is the owner's (the tool, the command: one
# selection is one job there); the review's own page starts a job for each of its requests.
AGAIN_FROM_A_REVIEW = (" This job cannot be resumed. Where it was submitted to a review by its owner "
                       "(submit_execution_review, the tool or the command), a second such submission of the same "
                       "selection is answered with this job: stop that review and start a new one for the same "
                       "selection, then submit. (A Submit of the review's page starts another job.)")
# Said before it where the batch ran out of the time it had asked for: waiting for the scheduler changes nothing.
RAN_OUT_IN_FREEZE = (" The scheduler ran the batch, and the batch was not done in the time it had asked for: a new "
                     "job with the same settings asks for the same time and ends the same way. Give the next one a "
                     "longer time for a batch (check_executor time_minutes), or leave its check_executor at auto, "
                     "under which a job whose node cannot be used in its freeze runs its checks on this machine.")


def _lost_in_freeze(error, config, check_executor):
    kept = getattr(error, "kept", None)
    try:
        asked = check_executor.normalize(config.get("check_executor") or {"kind": "local"})["kind"]
    except (ValueError, TypeError, AttributeError):
        asked = None
    said = ("The compute node this job's checks run on could not be used while it was being frozen ("
            + _closed(public_reason(str(error))) + "), and nothing continues a job from there.")
    if kept == check_executor.ASKED_FOR_A_NODE or (kept is None and asked == "slurm"):
        return said + (" Its owner asked for a compute node (check_executor slurm), so its checks were not moved to "
                       "this machine. Start it again once the scheduler can run a batch, or with check_executor "
                       "auto (the default): such a job moves its checks to this machine by itself when its node "
                       "cannot be used before its contract is sealed. A batch waits queue_timeout seconds in the "
                       "queue before that, ten times as long after the probe, and runs for time_minutes at most.")
    if kept == check_executor.NEEDS_A_GPU:
        return said + (" Its checks need a GPU, which this machine has not, so they were not moved here. Start it "
                       "again once the scheduler can run a batch.")
    after = _after_memory(error)
    if kept == check_executor.HELD_TOO_MUCH and after is not None:
        # The request that was sent once more ended another way (what ``said`` holds): both are said.
        own = ("That request ran out of the time it had asked for: give the next job a longer time for a batch as "
               "well (check_executor time_minutes)." if getattr(error, "cause", None) == check_executor.RAN_OUT
               else "Start the next job once the scheduler can run a batch.")
        return said + (" " + after[0][0].upper() + after[0][1:] + ". Its checks were not moved to this machine: as "
                       "many of them at once would hold as much memory here, beside the job's own worker. " + own
                       + " A new job with the same settings " + after[1] + ". " + _memory_advice(error))
    if kept == check_executor.HELD_TOO_MUCH:
        return said + (" Its checks were not moved to this machine: as many of them at once would hold as much "
                       "memory here, beside the job's own worker. A new job with the same settings asks for the same "
                       "memory and ends the same way. " + _memory_advice(error))
    if kept == check_executor.NOT_GONE:
        return said + (" Its checks were not moved to this machine: the scheduler did not show that the batches "
                       "the job had sent are gone, and one that still runs would run beside the checks here. Start "
                       "it again once the scheduler answers, or with check_executor local.")
    return said + " Start it again once the scheduler can run a batch, or with check_executor local."


def _memory_advice(error):
    """What the owner of a job whose batch the scheduler ended for its memory gives the next job, by what the
    error keeps of the batch (check_executor.SlurmExecutor._held_too_much: ``memory``, its megabytes, and
    ``at_once``, how many checks it ran at once, the halved number last): more memory for a batch, or fewer
    checks at once in as much memory.

    "Fewer at once" alone is no advice: a job that names no memory asks by the most it runs at once
    (SlurmExecutor._memory), so a next job that runs seven where this one's batch ran eight in 65536 MB asks
    for 32768 MB, less for each check than the batch that was ended had. So the lower number is named with
    ``memory_mb`` at the megabytes this batch had. Which number to lower is the batch's: ``workers`` for a
    batch of checks, the policy's ``max_workers`` for the knockout matrix (the event of the batch that was
    sent again names it). A batch that ran its checks one at a time has no number to lower.

    Of the request that was sent once more and ended another way (``after_memory``, _after_memory) the
    megabytes and the number are those of the batch the scheduler ended for its memory, the first number: what
    half of them hold was not seen."""
    memory, at_once = getattr(error, "memory", None), tuple(getattr(error, "at_once", None) or ())
    after = getattr(error, "after_memory", None)
    if isinstance(after, dict):
        memory, at_once = after.get("memory_mb"), (after.get("at_once"),)
    else:
        after = None
    had = type(memory) is int and memory > 0
    more = "more memory for a batch (check_executor memory_mb" + (", more than the %d MB this one had" % memory if had else "") + ")"
    if at_once and max(at_once) < 2:
        return "The batch ran its checks one at a time, so only " + more + " helps a next job."
    return ("Give the next job " + more + ", or fewer checks at once"
            + (" than the %d the batch ran when the scheduler ended it," % at_once[-1] if after
               else " than the %d the batch ran last" % at_once[-1] if at_once else "") + " in as much memory: a lower "
            "check_executor workers where the batch was one of checks, a lower check_validation max_workers where it "
            "was the knockout matrix, and with either memory_mb " + (str(memory) if had else "at the megabytes this "
            "batch had") + ", since a job that names no memory asks by the most it runs at once, which may then be less "
            "than this batch had.")


def _after_memory(error):
    """What a job says of a batch that the scheduler had ended for its memory where the request that was sent
    once more with half the checks at once ended another way, by what that request's error keeps
    (check_executor.SlurmExecutor._with_fewer: ``after_memory``, the megabytes, the first number of checks at
    once and the halved one): (what had happened before that request, what a job that sends the batch again
    does), or None for any other error.

    Before, such an error said only what became of the second request (it did not start in its time in the
    queue, its node failed), and a job under auto moved its checks to this machine for it: nothing told its
    owner that memory had ended the batch, or what to change."""
    kept = getattr(error, "after_memory", None)
    if not isinstance(kept, dict):
        return None
    memory, first, fewer = kept.get("memory_mb"), kept.get("at_once"), kept.get("fewer")
    return ("the scheduler had ended that batch for its memory before (its processes held more than "
            + ("the %d MB" % memory if type(memory) is int and memory > 0 else "what") + " it had asked for with "
            + str(first) + " checks at once), and this was the request the job sent once more with half of them at "
            "once (" + str(fewer) + ") and the same memory",
            "sends the batch with " + str(first) + " checks at once again, and once more with " + str(fewer)
            + " where the scheduler ends it for its memory again")


def _node_cause(error):
    """What happened to a job that waits because its compute node could not be used, what its
    owner does about it, and what became of the batch, by what the error says it was
    (check_executor.CAUSES): words for each cause, (None, None, "no check ran") for an error that
    names none, as such a wait always said. Before, every such wait was told as one that ran past
    the owner's queue limit, whatever it was: a submission the scheduler never answered read as a
    full queue. A batch that never started ran no check; of one that started, nothing is kept.

    Of the request that was sent once more after the scheduler had ended the batch for its memory
    (_after_memory) both are said: the words of that request's own cause, then what had happened
    before; its cause's advice, then what a resume sends and what to give the next job
    (_memory_advice). The first request ran, so nothing that batch ran is kept."""
    from . import check_executor
    unstarted, unkept = "no check ran", "nothing that batch ran is kept"
    if getattr(error, "starved", False):
        # A capture that is not kept because its checks that got no GPU left nothing to judge a candidate by
        # (check_executor.starved): the checks that need no GPU did run, and none of it is kept.
        unstarted = "nothing of that capture is kept"
    causes = {
        check_executor.UNANSWERED: (
            "the scheduler gave no answer when a batch of the job's checks was submitted, in none of the "
            "submissions the job made, and said that it has no job of that batch when it was asked afterwards",
            "Resume the job once the scheduler answers again.", unstarted),
        check_executor.REFUSED: (
            "the scheduler refused a batch of the job's checks",
            "Resume the job once the scheduler takes such a request (a limit that was reached); what it refuses "
            "every time (an account, a partition, a QOS the job's check_executor names) takes a new job that "
            "names what it accepts.", unstarted),
        check_executor.QUEUE_LIMIT: (
            "a batch of the job's checks did not start within the time it may wait in the scheduler's queue (the "
            "owner's queue_timeout for the job's first batch, ten times that for a later one)",
            "Resume the job once the scheduler runs batches again.", unstarted),
        check_executor.ALLOCATION_ENDED: (
            "the scheduler job that ran a batch of the job's checks ended while the batch ran",
            "Resume the job: the batch is sent again, to a scheduler job of its own.", unkept),
        check_executor.SCHEDULER_SILENT: (
            "the scheduler stopped answering while a batch of the job's checks was submitted, waited or ran",
            "Resume the job once the scheduler answers again.", unkept),
        check_executor.NO_RESULT: (
            "a batch of the job's checks ended on its compute node without a result",
            "Resume the job once the cause is gone; the batch's log in the job's check-batches folder says more.",
            unkept),
        check_executor.OUT_OF_MEMORY: (
            "the scheduler ended a batch of the job's checks because its processes held more memory than the batch "
            "had asked for"
            # (what the executor said names the memory and the numbers of checks at once: _held_too_much)
            + (", and again when the job sent it once more with half the checks at once"
               if len(getattr(error, "at_once", None) or ()) == 2 else ""),
            "A resume asks for the same memory and may end the same way. " + _memory_advice(error), unkept),
        check_executor.RAN_OUT: (
            "a batch of the job's checks ran out of the time it had asked the scheduler for",
            "Resume the job where a slow node may have been the cause; checks that need longer than a batch asks "
            "for take a new job whose check_executor names the time (time_minutes).", unkept),
        check_executor.SEVERAL_JOBS: (
            "the scheduler gave no answer when a batch of the job's checks was submitted, and then showed more "
            "than one job of that batch's name, none of which the job could take for the batch",
            # Whether the scheduler took the cancel of that name is on the error: it is not said where it did not.
            "Resume the job once the scheduler shows none of them any more: the job cancelled them by that name."
            if getattr(error, "cancelled", True) else
            "Resume the job once the scheduler answers again: it did not take the job's cancel of that name, which "
            "a resumed job asks for again before it sends anything.",
            unkept),
        check_executor.NOT_SENT: (
            "a performance measurement that goes to the partition for the batches that need GPUs (check_executor "
            "gpu_partition) needs longer than that partition lets a job run, so it was not sent",
            "A resume asks for the same minutes of the same partition and ends the same: it takes a new job whose "
            "check_executor names a gpu_partition that lets a job run that long, or none.", unstarted),
    }
    happened, advice, became = causes.get(getattr(error, "cause", None), (None, None, unstarted))
    after = _after_memory(error)
    if after is None:
        return happened, advice, became
    return ((happened or "a batch of the job's checks could not be run") + "; " + after[0],
            (advice or "Resume the job once the scheduler can run it again.") + " A resume " + after[1] + ". "
            + _memory_advice(error), unkept)


def _node_unusable(error, lead="The compute node this job's checks run on could not be used"):
    """How the message of a job that waits because its compute node could not be used begins:
    ``lead``, then what happened where the error says which it was (_node_cause), then what the
    executor said, as a public record may say it (public_reason). An error that names no cause
    gives ``lead`` and what the executor said: in every kind of job, since that is all its owner
    has to go by."""
    happened = _node_cause(error)[0]
    return lead + (": " + happened if happened else "") + " (" + _closed(public_reason(str(error))) + ")"


# What a message says in place of a check's number where the job's record numbers no such check.
UNNUMBERED = "one that has no number in the job's record (a designed test in its trial, an original test of the replay)"


def _check_number(name, config):
    """The number a check called ``name`` has in the record of ``config``'s job ("check-7": its place
    among the checks of the job's plan, or of its manifest while the job has no plan; an owner's
    delivery check is "candidate-check-2"), or None for a check that has none there (a designed
    test that is still being tried). A job's public record never holds a check's name."""
    try:
        plan = _read(Path(config["job_dir"]) / "plan.json")
    except (OSError, ValueError, KeyError, TypeError):
        plan = None
    listed = ((plan if isinstance(plan, dict) else config).get("manifest") or {}).get("checks") or []
    for prefix, checks in (("check-", listed), ("candidate-check-", config.get("candidate_checks") or [])):
        for index, check in enumerate(checks, 1):
            if isinstance(check, dict) and check.get("name") == name:
                return prefix + str(index)
    return None


def _gpus_asked(error, config):
    """One more sentence, or none, for the owner of a job that stops because a batch of its checks
    did not get to run: how many GPUs that batch asked the scheduler for, and which check made it
    ask for so many (check_executor's ``asked`` on the error). A batch asks for as many GPUs on
    one node as its most demanding check declares, so one check with a large number is what the
    whole batch waited for or was refused for; the check is named by its number in the job's
    record (_check_number). Before, the message gave the count of GPUs at most, and an owner
    could not tell which of dozens of checks to change. Never raises: it is asked while the
    job's stop is recorded.

    Two things about such a request are a site's and are settings of the job (check_executor
    gpu_request and gpu_minimum): the form it is written in, and the fewest GPUs a job is given.
    Where the batch asked for more than its checks declare because of the second, or of the
    owner's ``gpus``, the message says so. Where the scheduler refused the batch, or answered the
    submission in words of no known cause, it says how the request was written and
    names both settings: a site that refuses the job-scoped ``--gpus``, or gives a job whole
    nodes only, answers in its own words (which the stop quotes before this), and nothing here
    tries another form or number by itself."""
    try:
        asked = getattr(error, "asked", None)
        if not isinstance(asked, dict) or not asked.get("gpus"):
            return ""
        gpus = asked["gpus"]
        from . import check_executor
        try:
            settings = check_executor._settings(config)
        except Exception:  # a job whose settings cannot be read is told what the batch asked for all the same
            settings = {}
        more = ""
        if settings.get("gpu_minimum") == gpus and asked.get("declared") != gpus:
            more += (" The job's check_executor has every batch that needs GPUs ask for " + str(gpus)
                     + " at least (gpu_minimum).")
        elif settings.get("gpus") == gpus and asked.get("declared") != gpus:
            more += " The job's check_executor has every batch ask for " + str(gpus) + " (gpus)."
        # A refusal, and any other answer of the scheduler to the submission that took nothing of it: a
        # site's filter refuses in its own words, which name no cause this module knows.
        if getattr(error, "cause", None) == check_executor.REFUSED or (
                isinstance(error, check_executor._NotStarted) and not isinstance(error, check_executor._Unanswered)
                and getattr(error, "cause", None) is None):
            more += (" The request was written " + check_executor.gpu_option(settings, gpus) + ". Where the "
                     "scheduler refuses that form of it, or gives a job no fewer GPUs than some number, a new "
                     "job's check_executor says so: gpu_request (\"gpus-per-node\" writes --gpus-per-node=N, "
                     "\"gres\" writes --gres=gpu:N) and gpu_minimum (the fewest GPUs a batch that needs any "
                     "asks for).")
        said = (" The batch asked the scheduler for " + str(gpus) + (" GPU" if gpus == 1 else " GPUs")
                + " on one node")
        if not isinstance(asked.get("check"), str):
            # No check of the batch declares any: the owner's setting asks for them for every batch, or the
            # batch is a performance measurement.
            return said + "." + more
        declared, number = asked.get("declared"), _check_number(asked["check"], config)
        which = number or UNNUMBERED
        if declared == gpus:
            return (said + ", as many as its most demanding check declares: " + which + " (\"gpus\": "
                    + str(declared) + "). A check declares the fewest GPUs its command runs with; one that "
                    "no node can give that many is no check of this job." + more)
        return (said + "; the check of it that declares the most is " + which + " (\"gpus\": " + str(declared) + ")."
                + more)
    except Exception:  # a message is never worth the record of the stop
        return ""


def _closed(said):
    """``said`` with every bracket it opens closed: a public record ends a line where a path begins
    (public_reason), which takes the bracket behind the path with it ("... (see <path>")."""
    return said + ")" * max(0, said.count("(") - said.count(")"))


def _budget(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 < value <= 604800:
        raise ValueError(label + " must be finite, positive and at most one week")
    return float(value)


def _now():
    return datetime.now(timezone.utc).isoformat()


# Private records (see records.py); other layers import these names.
_save, _read, _lock = records.write_json, records.read_json, file_lock


def _read_comparison(path):
    """A candidate's comparison with the original, as the fixed job that saved it reads its own copy: with
    the bound a comparison has (records.MAX_COMPARISON_BYTES). Under the general bound a job could save a
    comparison of more than 32 MiB and then stop at its own decision."""
    return _read(path, limit=records.MAX_COMPARISON_BYTES)


def _sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _file_hashes(paths):
    return {str(path): _sha256(path) for path in paths}


def _git(root, *arguments, check=True, input_data=None):
    """Git on ``root`` itself, never redirected by inherited variables (see repository.run_git)."""
    result = run_git(Path(root), "-c", "commit.gpgsign=false", *arguments, timeout=120,
                     input=b"" if input_data is None else input_data)
    if check and result.returncode:
        # Detailed diagnostics stay in the private worker log, never public status.
        raise RuntimeError("Git operation failed: " + result.stderr.decode("utf-8", errors="replace"))
    return result


def _text_git(root, *arguments):
    return _git(root, *arguments).stdout.decode("utf-8").strip()


def _project_path(config, checkout):
    return Path(checkout) / config.get("project_subdir", "")


def _job_worktree(config):
    return _project_path(config, Path(config["job_dir"]) / "worktree")


def _project_files(config, files):
    """Read a checkpoint's checkout-relative file map from the reviewed project."""
    prefix = config.get("project_subdir")
    if not prefix or files is None:
        return files
    return {name[len(prefix):]: entry for name, entry in files.items() if name.startswith(prefix)}


def _github_branch_url(remote_url, branch):
    scp = re.fullmatch(r"(?:[^@\s]+@)?github\.com:([^\s]+)", remote_url, re.I)
    if scp:
        path = scp.group(1)
    else:
        try:
            parsed = urlsplit(remote_url)
            if parsed.hostname != "github.com" or parsed.scheme not in {"https", "ssh", "git"}:
                return None
            path = parsed.path
        except ValueError:
            return None
    parts = path.strip("/").split("/")
    if len(parts) != 2:
        return None
    organization, repository = parts
    if repository.endswith(".git"):
        repository = repository[:-4]
    if any(
        value in {".", ".."} or not re.fullmatch(r"[A-Za-z0-9_.-]+", value)
        for value in (organization, repository)
    ):
        return None
    return (
        "https://github.com/" + organization + "/" + repository + "/tree/" + quote(branch, safe="")
    )


def _identity(root, taken=None):
    """What a review holds of its original, read again from the tree. ``taken``, a list, is given
    the snapshot it was read from, for a caller that reads more of the same tree at once."""
    snapshot = collect_snapshot(root)
    if taken is not None:
        taken.append(snapshot)
    inventory = source_inventory(root)
    return {
        "head": snapshot["git_head"],
        "inventory": inventory,
        "monitored": {
            name: entry["sha256"]
            for name, entry in snapshot["files"].items()
            if entry.get("kind") in {"source", "test", "dependency"}
        },
        "complete": snapshot["complete"],
    }


_RUNTIME_CACHES = frozenset({".pytest_cache", "__pycache__"})


def _private_or_cache(name):
    """nanolize private records and runtime caches are never candidate resources."""
    return any(is_private_state(part) or part in _RUNTIME_CACHES for part in Path(name).parts)


# Said where a tree cannot be bound for the directory of a submodule (here and in leaf_test_design._copied).
_GITLINK_HELD = (" (the directory of a Git submodule, which a job holds as the empty directory its commit gives "
                 "it: something was written into it, or the submodule was fetched there)")


def _candidate_tree(root):
    """Bind every tracked byte and nonignored resource, not only source LOC.

    nanolize private records and the same runtime caches excluded by _commit are not
    implementation resources. Other new files must not appear during checks.
    Symlinks bind their link text without following a target outside the checkout.
    An uninitialized submodule, the empty directory every new worktree has at a
    gitlink, binds its recorded commit; a populated one is still refused.
    """
    root = git_worktree(root)
    names, gitlinks = set(), {}
    for entry in filter(None, _git(root, "ls-files", "--stage", "-z").stdout.decode().split("\0")):
        meta, name = entry.split("\t", 1)
        names.add(name)
        if meta.startswith("160000 "):
            gitlinks[name] = meta.split()[1]
    names.update(filter(None, _git(root, "ls-files", "--others", "--exclude-standard", "-z").stdout.decode().split("\0")))
    files = {}
    for name in sorted(names):
        if _private_or_cache(name):
            continue
        path = Path(root) / name
        if path.is_symlink():
            files[name] = {"kind": "symlink", "target": os.readlink(path)}
        elif path.is_file():
            digest = hashlib.sha256()
            with path.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
            files[name] = {"kind": "file", "sha256": digest.hexdigest(), "mode": path.stat().st_mode & 0o777}
        elif not path.exists():
            files[name] = {"kind": "missing"}
        elif name in gitlinks and path.is_dir() and not any(path.iterdir()):
            files[name] = {"kind": "gitlink", "commit": gitlinks[name]}
        else:
            raise ValueError("Cannot bind non-file candidate resource: " + name + _GITLINK_HELD * (name in gitlinks))
    return {"head": _text_git(root, "rev-parse", "HEAD"), "files": files,
            "tracked_clean": _git(root, "diff", "--quiet", "--no-ext-diff", "HEAD", "--", check=False).returncode == 0}


def _original(config, taken=None):
    """Refuse a tree that is no longer the reviewed original. ``taken``: see _identity."""
    root = Path(config["root"])
    checkout = checkout_root(root, config.get("project_subdir", ""))
    current = _identity(root, taken)
    expected = config["original"]
    if (
        current != expected
        or _git(
            checkout, "diff", "--quiet", "--no-ext-diff", config["base_commit"], "--", check=False
        ).returncode
    ):
        raise SourceVersionChanged("The reviewed source version changed")
    if config.get("size_measurement") is not None:
        from .code_size import measure_code_size

        from .code_size import carried_files
        if measure_code_size(root, carried=carried_files(config["size_measurement"])) != config["size_measurement"]:
            raise SourceVersionChanged("The reviewed source and configuration token inventory changed")


_replace = workflow._expand  # "{name}" placeholders in every string of a nested value: one function for both modules


STEP_PROGRESS = "step_progress"  # in a job's public record: how far its running step is (step_progress)


def _update_public(job_dir, change, *, timeout=None):
    """Serialize a public.json read-modify-write across the worker and controllers.

    ``change`` receives the current record and returns the record to save, or None
    to keep it. The lock also covers side effects ``change`` performs, such as
    writing cancel.json only while the job is still active. ``timeout`` bounds the
    wait for controllers (see RECORD_LOCK_TIMEOUT); the worker always waits.
    """
    job_dir = Path(job_dir)
    with _lock(job_dir / "public.lock", timeout=timeout):
        record = _read(job_dir / "public.json")
        updated = change(record)
        if updated is None:
            return record
        _save(job_dir / "public.json", updated)
        return updated


def _with_event(record, phase, message, status, **fields):
    """Append one public event; ``event_codes`` (enum strings only) stay on that event."""
    codes = fields.pop("event_codes", None)
    if status != "paused":
        record.pop("waits_for", None)  # what a pause waited for (_paused) ends with the pause
    if status != "running":
        # How far a step was (step_progress) is said of a running job alone: a record that ends, pauses or
        # is queued again (a killed worker settled by a poll, a cancel, a resume) keeps no step's progress.
        record.pop(STEP_PROGRESS, None)
    record.update(status=status, phase=phase, **fields)
    event = {"phase": phase, "message": message, "time": _now()}
    if codes:
        event["codes"] = list(codes)
    record["events"] = (record.get("events", []) + [event])[-100:]
    return record


def _paused(record, message, **fields):
    """A job's record once it waits for its owner with its checkpoint kept: a controller job its
    owner holds or whose controller asks, and any job that waits for a budget or for its compute
    node (``waits_for``, see WAITS). A question or a request it waits on is not saved here: _pause
    reads those whenever the status is read. A pause is no failure, so an earlier launch's error
    does not stay on the record."""
    record.pop("error", None)
    record.pop("waits_for", None)
    return _with_event(record, "paused", message, "paused", resume_available=True, **fields)


# What a paused job waits for besides its owner's word (the record's waits_for): more run time,
# more tokens, the compute node its checks run on, an original that no longer changes while its
# first baseline is captured, a runner that passes the trial call of the job's first step, or a
# controller agent that answers at a stop it may override (ControllerUnanswered), or its owner's word on a
# selection whose scope baseline found more failures than a job goes on with by itself (ScopeFailures) (see _worker).
WAITS = ("budget_exhausted", "token_budget_exhausted", "check_executor_unavailable", "checks_unrunnable",
         "original_changed", "runner_trial_failed", "controller_unavailable", "scope_failures")
UNRUNNABLE = "unrunnable-checks.json"  # in a job directory: the checks its freeze found it cannot execute here


def _verified_candidate(config):
    """Whether the job has verified a candidate at all: what a delivery at the end of a budget
    delivers. False when that cannot be told.

    The answer is the job's, whoever asks: its worker when it pauses and offers the delivery, and
    its owner's resume that takes the offer, in another process with another environment. So a
    controller job's evidence is read under the check environment of the job's own newest
    observation (ledger.as_last_observed). Read under the asking process's, every comparison the
    worker made counted as made elsewhere: the pause offered --deliver and the owner's resume
    answered that no candidate was verified yet."""
    from .job_tools import pipeline
    try:
        if pipeline(config):
            return _progress(config).get("verified_attempt") is not None
        from .job_tools import ledger, read_state
        from .strategies import advice
        state = read_state(config)
        with ledger.as_last_observed(state):
            return any(step.get("evidence") for step in advice.recorded(state) if "attempt" in step)
    except Exception:
        return False


def _budget_pause(waits, config, directory):
    """What a job that waits for a budget tells its owner: what it lacks, and only the ways on that
    work. More time is always one; the best candidate there is can be delivered only when one was
    verified and time is left for its delivery.

    Each way is named twice, as the command's option and as the argument of resume_execution_job:
    the sentence is the pause's event, which a host reads in the job's status, and the refusal of
    a resume without what the job waits for, which reaches a caller of the MCP tool as it reaches
    the command's (mcp_server._invoke)."""
    spent = _budget_remaining(directory, config) <= 0
    deliverable = _verified_candidate(config) and not spent
    tokens = waits == "token_budget_exhausted"
    lacks = ("The owner's token limit is spent" + (", and so is the job's run time," if spent else "") if tokens
             else "The job's run time is spent")
    more = (("add tokens and run time (nanolize job-resume --add-tokens N --add-seconds N, or extra_tokens and "
             "extra_seconds)" if spent
             else "add tokens (nanolize job-resume --add-tokens N, or extra_tokens)") if tokens
            else "add run time (nanolize job-resume --add-seconds N, or extra_seconds)")
    return (lacks + " and nothing accepted can be delivered. The job keeps its candidates and evidence: " + more
            + (", or resume with --deliver (or deliver) for the best candidate there is." if deliverable
               else " to continue." + ("" if spent else " No candidate was verified yet, so there is none to deliver.")))


def _trial_pause(error):
    """What a job whose runner failed the trial of its first step (``error``, a RunnerTrialFailed)
    tells its owner: which runner failed and how, in nanolize's words (what the runner printed
    is the provider's text and stays in the job's private record), and what to do. A runner
    whose fault is that it reports no usage ran jobs before the trial existed, with its usage
    recorded as unavailable: its owner is told how to run it that way again. A job whose Codex
    sessions are not kept out of its state (RunnerUnconfined) is told what that takes."""
    if isinstance(error, RunnerUnconfined):
        from . import codex_boundary
        return codex_boundary.pause(error)
    return (str(error) + " Nothing was prepared and nothing else was run. What each failing runner printed last "
            "is in the job's private runner-trial.json. Repair the runner or its settings, then resume the job "
            "(nanolize job-resume): the trial is made again and the job goes on once every runner passes."
            + (" A runner that only reports no usage can run a job as before, with its usage uncounted: cancel "
               "this job and start one without the trial (nanolize review --no-runner-trial, or "
               "runner_trial=false)." if "no_usage" in error.reasons else ""))


# How a check of each kind (check_executor.UNRUNNABLE_KINDS) that its owner excluded because it cannot be
# executed here is reported: none of them runs, and none is a failure or anything a repair is asked for.
EXCLUDED_REPORTED = {
    "behavior": "behavior checks run on neither side and are listed as no criteria (excluded_cannot_run_here), "
                "which leaves the original baseline unverified, a gap of delivery",
    "delivery": "the owner's delivery checks are listed as not run, a gap (owner_delivery_checks_not_passed)",
    "installation": "installation checks are not run, which leaves installation not passed, a gap "
                    "(installation_not_passed)",
    "preparation": "preparation recipes are not run, and the environment is prepared without them",
}


def _unrunnable_gate(config):
    """As a job's freeze starts: stop for the owner (ChecksUnrunnable) when checks of the job cannot
    be executed where they run (check_executor.unrunnable_kinds), unless the owner already
    excluded them.

    Nothing was created or observed, so the job continues from here whatever the owner decides:
    a resume with the exclusion runs it without those checks (none of them runs; how each kind
    is reported is EXCLUDED_REPORTED, which the pause says for the kinds the job has), and a plain
    resume looks again, after the owner made a GPU or a compute node available. Their names stay
    with the job (UNRUNNABLE), never in its public record."""
    from . import check_executor
    directory = Path(config["job_dir"])
    kinds = check_executor.unrunnable_kinds(config)
    names = [name for found in kinds.values() for name in found]
    if not names:
        (directory / UNRUNNABLE).unlink(missing_ok=True)
        return
    where = check_executor.resolved(config)
    _save(directory / UNRUNNABLE, {"checks": names, "needs": "gpu", "excluded": bool(config.get("exclude_unrunnable_checks")),
                                   "where": {"kind": where["kind"], "reason": where.get("reason")},
                                   "kinds": {kind: len(found) for kind, found in kinds.items()}})
    if config.get("exclude_unrunnable_checks"):
        return
    if os.environ.get(check_executor.ENVIRONMENT) != "local":
        (directory / check_executor.STATE).unlink(missing_ok=True)  # nothing was observed: a resume decides again
    # The job stops in its freeze: the pages show the wait there.
    _event(directory, "preparing", "Checks of the job cannot be executed where its checks run.")
    here = ("its checks run on this machine (" + public_reason(where.get("reason")) + ")"
            if where["kind"] == "local" else "its installation checks and preparation recipes run on this machine")
    error = ChecksUnrunnable(str(len(names)) + " of this job's checks need a GPU and none can be used: " + here
                             + ", which has no GPU")
    error.kinds = list(kinds)
    raise error


def _pause(directory):
    """Why a paused job waits, read from the job's own records whenever its status is read, so an
    answer shows at once: the controller's questions the owner has not answered and the revision
    request it waits to have authorized (its state head's ``awaiting``; no resume until both are
    settled), else what its record says stopped it (``waits_for``: a budget, its compute node,
    checks it cannot execute, a runner that failed its trial, a controller agent that did not
    answer: WAITS), else only the owner's resume."""
    from .job_tools import ledger
    from .job_tools.manage import waiting
    questions, progress = waiting(directory), Path(directory) / stages.STATE
    try:
        awaited = ledger.head(_read(progress) if progress.is_file() else {})["awaiting"] or {}
    except (OSError, ValueError):
        awaited = {}
    requested = [awaited["id"]] if awaited.get("kind") == "authorization" else []
    try:
        waits = _read(Path(directory) / "public.json").get("waits_for")
    except (OSError, ValueError):
        waits = None
    return {"reason": "awaiting_clarification" if questions else "awaiting_authorization" if requested
            else waits if waits in WAITS else "owner_hold", "awaiting": questions + requested}


def _event(job_dir, phase, message, status="running", *, reopen=False, **fields):
    """Append a public event without ever losing a terminal record to a race.

    A terminal status changes only through an explicit resume (``reopen``) or a
    later terminal record of a job that has no saved result.
    """
    job_dir = Path(job_dir)

    def change(record):
        current = record.get("status")
        if current in TERMINAL and not reopen:
            if status not in TERMINAL:
                if status in {"running", "queued"}:
                    # Distinct from a cancellation: the worker leaves this record as it is.
                    raise JobAlreadyTerminal("The job already has a terminal status")
                return None
            if record.get("result") and status != current:
                return None
        if status in {"running", "queued"} and (job_dir / "cancel.json").exists():
            raise _stopping(JobCancelled("Owner requested cancellation"))
        return _with_event(record, phase, message, status, **fields)

    return _update_public(job_dir, change)


def step_progress(job_dir, tool, **fields):
    """Say how far a long step of the job is, in one field of its public record and never in an
    event: ``step_progress`` becomes ``{"tool": tool, "updated": <time>, **fields}``; ``tool`` None
    takes the field out (the step ended). A page shows it while the job runs that tool; a job's
    events, which the pages and the tests of a job's course read in order, are as they were.

    Counts, stage names and times only, as an event would hold. A record that is terminal is left
    as it is (a cancellation that came meanwhile), and nothing here fails the step that reports: a
    record that cannot be read or written keeps what it had. The step takes the field out when it
    ends; where it cannot (its worker was killed, the record ended first, a step that goes on in
    the background of a worker that stopped), the event that gives the record another status than
    running does (_with_event)."""
    def change(record):
        if record.get("status") in TERMINAL:
            return None
        if tool is None:
            return record if record.pop(STEP_PROGRESS, None) is not None else None
        record[STEP_PROGRESS] = {"tool": tool, "updated": _now(), **fields}
        return record
    try:
        _update_public(job_dir, change)
    except (OSError, ValueError):
        pass


def _finite(value):
    return type(value) in {int, float} and math.isfinite(value)


def _deadline(config):
    """Absolute end of the current launch window; a config run without a launch (direct
    pipeline runs, standalone repair) ends at creation + budget."""
    deadline = config.get("deadline_epoch")
    return deadline if _finite(deadline) else config["created_epoch"] + config["job_timeout"]


def _consumed_seconds(directory, config):
    """Active run time charged to this job's budget.

    Each launch (the first run or a resume) records the time already consumed and
    its own window ends at ``deadline_epoch``. The worker persists elapsed time in
    budget.json, so time spent cancelled, crashed or awaiting a resume is not charged.
    """
    consumed = config.get("consumed_before_launch")
    consumed = float(consumed) if _finite(consumed) else 0.0
    recorded = _budget_record(directory).get("consumed_seconds")
    if _finite(recorded):
        consumed = max(consumed, float(recorded))
    return min(max(consumed, 0.0), float(config["job_timeout"]))


def _budget_record(directory):
    try:
        return _read(Path(directory) / "budget.json")
    except (OSError, ValueError):
        return {}


def _budget_remaining(directory, config):
    return float(config["job_timeout"]) - _consumed_seconds(directory, config)


# What follows the last full comparison (compare_performance only in a job that has it).
WRAP_UP_TOOLS = ("run_checks", "check_installation", "compare_performance")


def _wrap_up(job_dir):
    """Seconds this job's latest full comparison, owner checks, installation check and performance
    measurement took, by its journal, each under its tool's name."""
    from .job_tools import read_journal
    latest = {}
    for entry in read_journal(job_dir):
        seconds = entry.get("duration_seconds")
        if entry.get("kind") != "op" or entry.get("status") != "ok" or not _finite(seconds):
            continue
        if entry.get("tool") == "compare_behavior" and not (entry.get("params") or {}).get("check_names"):
            latest["compare_behavior"] = seconds
        elif entry.get("tool") == "run_checks" and (entry.get("params") or {}).get("check_names") is not None:
            continue  # a run of some checks says nothing of what the run of all of them takes
        elif entry.get("tool") == "compare_performance" and (
                entry.get("outcome") in {"not_evaluated", "no_criteria", "disabled", "not_declared"}
                or (entry.get("result") or {}).get("repeated")):
            continue  # a call that measured nothing says nothing of what a measurement takes
        elif entry.get("tool") in WRAP_UP_TOOLS:
            latest[entry["tool"]] = seconds
    return latest


def _measured_wrap_up(job_dir):
    """The sum of _wrap_up; None before a full comparison has ended."""
    latest = _wrap_up(job_dir)
    return sum(latest.values()) if "compare_behavior" in latest else None


def _performance_reserve(config, directory, latest):
    """Seconds kept for measuring the final candidate's performance until this job has measured one
    (then ``latest``, the journal's times, has it): what validating the frozen benchmarks took at
    freeze, which ran every benchmark about as often. 0 for a job without performance acceptance."""
    from . import performance
    if not performance.enabled(config) or "compare_performance" in latest:
        return 0
    try:
        seconds = (performance.contract(directory) or {}).get("validation_seconds")
    except (OSError, ValueError):
        seconds = None
    return seconds if _finite(seconds) and seconds > 0 else 0


def _work_deadline(config):
    """When authoring stops: the deadline less a reserve to verify and deliver the final candidate.

    The reserve is 300 s plus one and a half times what this job's own latest full comparison,
    owner checks, installation check and performance measurement took (_measured_wrap_up). Before a full
    comparison has ended it is 300 s plus three times the frozen original run time of the retained
    checks (the only ones the baseline ran): a comparison runs them and measures the candidate
    around them. A check's time is there what its run took as a whole: its command, and putting
    its places in order before and after it (``staging_seconds``: an install that is lent to it).

    The reserve has no upper limit: one that is too small ends at the hard deadline, where the
    job fails and delivers nothing (before, it was at most a quarter of the budget, so a job whose
    comparison takes 40 minutes kept 30 of a two-hour budget). Only a budget under twenty minutes,
    of which the fixed 300 s alone is more than a quarter, keeps a quarter as its limit: without
    it such a job could not call an author at all.
    """
    directory = Path(config["job_dir"])
    latest = _wrap_up(directory)
    if "compare_behavior" not in latest:
        checks = _read(directory / "baseline-result.json")["checks"]
        reserve = 300 + 3 * sum((check.get("duration_seconds") or 0) + (check.get("staging_seconds") or 0)
                                for check in checks)
    else:
        reserve = 300 + 1.5 * sum(latest.values())
    reserve += 1.5 * _performance_reserve(config, directory, latest)
    if config["job_timeout"] < 4 * 300:
        reserve = min(reserve, config["job_timeout"] / 4)
    return _deadline(config) - reserve


def _typical_author_seconds(config):
    """The median run time of this job's author calls that ended by themselves; None before one has."""
    seconds = sorted(item["duration_seconds"] for item in author_usage(config["job_dir"])
                     if item.get("exit_code") == 0 and _finite(item.get("duration_seconds")))
    return seconds[len(seconds) // 2] if seconds else None


def _author_time_left(config):
    """Whether a new author call may start: the time one of this job's calls typically takes must
    remain before the work deadline. That is the median of its calls that ended by themselves, at
    least 600 s and never more than runner_timeout; before any call has ended, min(runner_timeout,
    600 s) as it always was. A call started with less would be stopped at the deadline and paid for."""
    typical = _typical_author_seconds(config) if "job_dir" in config else None
    return _work_deadline(config) - time.time() >= min(config["runner_timeout"], max(600, typical or 0))


def _window_spent(directory, config):
    """Whether a stopped launch ran out of time, rather than stopping early.

    Uses the worker's recorded active time when this launch wrote one, so a worker
    that crashed early and is noticed hours later stays resumable.
    """
    generation = config.get("launch_generation")
    if generation is not None and _budget_record(directory).get("launch_generation") == generation:
        return _budget_remaining(directory, config) <= BUDGET_HEARTBEAT_INTERVAL
    return time.time() >= _deadline(config)


def _record_consumed(directory, config):
    """Persist this launch's elapsed active time (worker heartbeat and exit)."""
    launched = config.get("launch_epoch")
    if not _finite(launched):
        return
    base = config.get("consumed_before_launch", 0.0)
    base = float(base) if _finite(base) else 0.0
    consumed = min(float(config["job_timeout"]), base + max(0.0, time.time() - launched))
    _save(Path(directory) / "budget.json", {"launch_generation": config.get("launch_generation"),
                                             "consumed_seconds": round(consumed, 3)})


def _job_runtime(config):
    """The nanolize code the job runs on, as its configuration records it (runtime.identity's version
    and digest), without the codes it ran on before (``history``, see _adopt_runtime). None where
    it recorded none."""
    saved = config.get("runtime")
    return {key: saved.get(key) for key in ("version", "digest")} if isinstance(saved, dict) else None


def _other_runtime(config):
    """Why this session may not resume the job as it is: it runs on other nanolize code. None otherwise."""
    saved, current = _job_runtime(config), runtime.identity()
    if saved == current:
        return None
    if saved is None:
        return "This job recorded no nanolize runtime, so no session can resume it; start a new run"
    if runtime_history(config):
        # Its owner took it onto that code: the same job, which goes on there. No new run is offered for
        # it, and no way back onto this code (other_code); the owner's word still takes it (adopt_runtime).
        return other_code(config)["note"]
    return ("This job runs on nanolize " + str(saved["version"]) + " (" + str(saved["digest"])[:12]
            + ") but this session runs " + current["version"] + " (" + current["digest"][:12]
            + "): resume it from a session on that version, or start a new run; or, where its operation "
            "contract is the one this code runs by, resume it with adopt_runtime (nanolize job-resume "
            "--adopt-runtime) to continue it on this code")


def _adoption_refused(config):
    """Why the owner's resume cannot take the job, which runs on other nanolize code (_other_runtime),
    onto this code. None where it can: both codes run by one operation contract, so they freeze,
    compare and deliver by the same rules, and what differs is how the work is done. A job that
    recorded no runtime says nothing this code could continue from, and one of another operation
    contract is refused before it takes a step whatever runs it (_require_runtime_contract)."""
    saved, current = _job_runtime(config), runtime.identity()
    if saved is None:
        return _other_runtime(config)
    job, here = str(config.get("operation_contract_digest")), _operation_digest()
    if job == here:
        return None
    return ("This job runs on nanolize " + str(saved["version"]) + " (" + str(saved["digest"])[:12]
            + ") under the operation contract " + job[:12] + ", and this session runs " + current["version"]
            + " (" + current["digest"][:12] + ") under the operation contract " + here[:12] + ": a job is taken "
            "onto other code only where both run by the same operation contract, so adopt_runtime does not "
            "continue it here. Resume it from a session on that version, or start a new run")


def _adopt_runtime(config):
    """The job's configuration once its owner took it onto this code. ``runtime`` becomes this
    code's identity and keeps, in ``history``, each code the job ran on before with the time it was
    left, oldest first. The history lies inside ``runtime``, which no owner profile counts
    (from_saved), so that a session on the earlier code still reads the job: it finds a job of
    other code, which it shows and cancels and does not resume.

    The code that is left is one the job ran on where a worker of it was started (_code_started);
    where none was (its launch failed, and the job was taken onward before it ran), its entry says
    ``started: false``, and no record calls it a code the job ran on. ``adopted_at_launch`` keeps
    what tells that later: the job's last launch when this code took it."""
    saved, current = config["runtime"], runtime.identity()
    left = {"version": saved.get("version"), "digest": saved.get("digest"), "left": _now(),
            **({} if _code_started(config) else {"started": False})}
    history = [entry for entry in saved.get("history") or [] if isinstance(entry, dict)]
    return {**config, "runtime": {**current, "history": [*history, left],
                                  "adopted_at_launch": config.get("launch_generation")}}


def _code_started(config):
    """Whether a worker of the code the job's configuration names was started: the job has a
    launch that was submitted (its lease is there), and for a code that took the job from another
    (_adopt_runtime) that launch is a later one than the last launch it found."""
    saved, generation = config.get("runtime"), config.get("launch_generation")
    if not generation or (isinstance(saved, dict) and "adopted_at_launch" in saved
                          and saved["adopted_at_launch"] == generation):
        return False
    return (Path(config["job_dir"]) / "launches" / str(generation) / "lease.json").is_file()


def _adoption_said(config):
    """The sentence a job's record says an adoption with (the event runtime_adopted), of the
    configuration _adopt_runtime made. Written before the worker of this code is started, so that a
    job is never left on a code its record does not name (a resume that dies in the launch); it
    says what is true from that moment: the job is continued on this code. Where the worker then
    cannot be started the record says so after it (_adoption_not_started)."""
    now, left = _job_runtime(config), config["runtime"]["history"][-1]
    before = (("it was taken onto " + str(left["version"]) + " (" + str(left["digest"])[:12] + ") before, of which "
               "no worker started," if left.get("started") is False
               else "it ran on " + str(left["version"]) + " (" + str(left["digest"])[:12] + ")"))
    return ("The owner took the job onto the nanolize code that resumes it: " + before + " and is continued on "
            + str(now["version"]) + " (" + str(now["digest"])[:12] + ") from here on. The operation contract is "
            "unchanged (" + str(config["operation_contract_digest"])[:12] + "): both codes freeze, compare and "
            "deliver by it, and what differs is how the work is done.")


def _adoption_not_started(config):
    """What the record says after an adoption whose worker could not be started."""
    now = _job_runtime(config)
    return ("The worker of the code the job was taken onto, " + str(now["version"]) + " (" + str(now["digest"])[:12]
            + "), could not be started: the job has not run on that code. It stays that code's and is resumed from it.")


def runtime_history(config):
    """The nanolize codes a job ran on before the one it runs on now, as a result states them: for
    each its version, the first 12 hex digits of its digest and the time it was left, oldest first.
    Empty for a job that was never taken onto other code (_adopt_runtime), which is every job but
    those: a result, a report and a trajectory name the history only where there is one. An entry
    of a code the job was taken onto and never ran on says ``started: false``."""
    saved = config.get("runtime")
    return [{"version": str(entry.get("version")), "digest": str(entry.get("digest"))[:12], "left": str(entry.get("left")),
             **({"started": False} if entry.get("started") is False else {})}  # a code no worker of which started
            for entry in (saved.get("history") if isinstance(saved, dict) else None) or [] if isinstance(entry, dict)]


# What an adopting resume of a pair's main job is told while its draft job is under way on its own code.
_DRAFT_UNDER_WAY = ("has not stopped (its status is %s), and a pair is taken onto other code together, once both "
                    "jobs have stopped: hold the pair (nanolize job-hold of the main job holds both) and resume the "
                    "main job with adopt_runtime when both are paused. Nothing was changed, and the holds that wait "
                    "for the workers stand")


def other_code(config, adoptable=False):
    """What a job's status says to a session of other nanolize code than the job runs on (``other_code``);
    None for a job of this session's code, which is every job but those, and for one that recorded no
    code. A session reads such a job's record and result as it reads any job's, and resumes none of it
    (_other_runtime), so its status withdraws the resume and lists no such action. Before, that was
    all it said: a host whose job its owner had taken onto newer code read "no resume, cancel only",
    took the job for lost and ended its run, and the job went on with nobody to follow it. The field
    says what is the case:

    - ``job`` and ``session``: the code the job runs on and this session's, each with its version and
      the first 12 hex digits of its digest;
    - ``since``, ``by`` and ``before``, where the job's owner took it onto that code (_adopt_runtime):
      when, that it was the owner's word (``owner``), and the code it was taken from. They say the last
      time the job was taken; ``left_this_code`` says when it left this session's code, where the
      history has that code (the same time for a job taken once, from this session's code);
    - ``read`` and ``resume``: this session reads the job and does not resume it;
    - ``adopt_runtime_available``, where the owner's adopting resume would continue the job on this
      session's code (``adoptable``: status found it stopped and of this code's operation contract);
    - ``note``: the same in a sentence, with what to do: follow the job to its end.

    A job that was taken onto other code is the same job, of the same contract: its note offers no new
    run and no way back onto this code, which would undo its owner's decision."""
    saved, current = _job_runtime(config), runtime.identity()
    if saved is None or saved == current:
        return None

    def short(code):
        return {"version": str(code.get("version")), "digest": str(code.get("digest"))[:12]}

    def said(code):
        return code["version"] + " (" + code["digest"] + ")"

    job, session, history = short(saved), short(current), runtime_history(config)
    answer = {"job": job, "session": session, "read": True, "resume": False}
    if history:
        left = history[-1]
        answer.update({"since": left["left"], "by": "owner", "before": short(left)})
        here = [entry["left"] for entry in history if short(entry) == session]
        if here:
            answer["left_this_code"] = here[-1]
        note = ("The job's owner took it onto nanolize " + said(job) + " at " + left["left"] + ", from nanolize "
                + said(answer["before"]) + (
                    " (it left this session's code at " + here[-1] + ")" if here and here[-1] != left["left"] else "")
                + ". It is the same job, under the same operation contract: this "
                "session, which runs " + said(session) + ", reads its status and its result as before and does not "
                "resume it. Follow it to its end; a resume of it is its owner's, from a session on that code.")
    else:
        note = ("The job runs on nanolize " + said(job) + " and this session runs " + said(session) + ": this "
                "session reads its status and its result and does not resume it; a session on that code does."
                + (" Its owner can take it onto this session's code where it should go on here (nanolize job-resume "
                   "--adopt-runtime): both run by one operation contract." if adoptable else ""))
    return {**answer, **({"adopt_runtime_available": True} if adoptable else {}), "note": note}


def _holder_path(config):
    lock = Path(config["active_lock"])
    return lock.with_name(lock.stem + "-holder.json")


@contextlib.contextmanager
def _holding(config, by):
    """Name the holder of the repository's execution lock, which the caller holds: the job and
    whether its worker (``by`` "worker") or its owner's call by hand ("owner") holds it. Jobs that
    wait for the lock say whose turn it is, and a status read knows that no worker runs a job its
    owner holds by hand (see _lock_holder). The record goes before the lock is released."""
    path = _holder_path(config)
    identity = process_identity(os.getpid()) or {}
    process = {"host": socket.gethostname(), **{key: identity.get(key) for key in ("pid", "start", "uid")}}
    _save(path, {"job_id": config.get("job_id"), "job_dir": str(config["job_dir"]), "by": by, "process": process})
    try:
        yield
    finally:
        path.unlink(missing_ok=True)


def _lock_holder(config):
    """The holder record of the job's repository execution lock while its process lives (one on
    another host is taken at its word), else None."""
    try:
        holder = _read(_holder_path(config))
        process = holder["process"]
        if process.get("host") == socket.gethostname() and not process_matches(process):
            return None
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return None
    return holder


def _by_hand(directory):
    """Whether the owner's call by hand holds the job in ``directory`` now (job_debug._manual): no
    worker runs it then, so none can have stopped, and a resume would make a second writer."""
    try:
        config = _read(Path(directory) / "config.json")
    except (OSError, ValueError):
        return False
    holder = _lock_holder(config) or {}
    return holder.get("by") == "owner" and holder.get("job_dir") == str(config["job_dir"])


def _has_checkpoint(directory):
    """A seal without its record is an interrupted checkpoint commit that recovery completes."""
    directory = Path(directory)
    return (directory / "checkpoint.json").is_file() or (directory / "checkpoint-seal.json").is_file()


def _holds_at(job_dir, config=None):
    """When a hold asked of the job now takes effect (job_runner._held): ``current_step``, after the
    step it is in, for a job with a checkpoint and for a controller job at any time (its freeze goes
    on after the steps that ran); ``first_checkpoint`` for a fixed job that has none yet, whose
    freeze runs to its end first. A configuration that cannot be read counts as a fixed job's."""
    if _has_checkpoint(job_dir):
        return "current_step"
    from .job_tools import ledger
    try:
        config = config if config is not None else _read(Path(job_dir) / "config.json")
        return "current_step" if ledger.enabled(config) else "first_checkpoint"
    except (OSError, ValueError, AttributeError):
        return "first_checkpoint"


def _refuse_resume(directory, error):
    """Stop offering a resume that can never succeed; the detailed reason stays private."""
    directory = Path(directory)
    _save(directory / "resume-refusal.json", {"type": type(error).__name__, "message": str(error), "time": _now()})
    message = "Resume refused: " + ("the job time budget is exhausted." if isinstance(error, JobBudgetExceeded)
                                    else error.public_reason)

    def refuse(current):
        if current.get("resume_available") is False:
            return None
        if current["status"] == "paused":  # it waited for a resume that can never come: it has failed
            return _with_event(current, "failed", message, "failed", error=message, resume_available=False)
        return _with_event(current, current.get("phase") or "failed", message, current["status"],
                           resume_available=False)

    _update_public(directory, refuse)


def _refused_for_good(directory):
    """Whether a resume of the job was refused for a reason that no budget mends (its evidence, its
    configuration): such a job never becomes one that waits for more run time."""
    path = Path(directory) / "resume-refusal.json"
    if not path.is_file():
        return False
    try:
        return _read(path).get("type") != "JobBudgetExceeded"
    except (OSError, ValueError):
        return True


def _owner_stop(directory, record, action):
    """Record that the owner held or cancelled (``action``) the job whose public record is ``record``
    (OWNER_STOP): a public review's visitor may not resume it until the owner has (the owner's stop
    wins, ExecutionController.resume). A job with its result has nothing left to stop."""
    if not record.get("result"):
        _save(Path(directory) / OWNER_STOP, {"action": action, "time": _now()})


def _waits_for_scope(record):
    """Whether ``record`` (a job's public record) is of a job that is paused for its scope baseline
    (ScopeFailures). That pause waits for its owner's word on that job, which is a resume by its
    own id: the resume of a pair's main job does not take such a draft job along
    (ExecutionController._resume_draft)."""
    return record.get("status") == "paused" and record.get("waits_for") == "scope_failures"


def _phase_before_cleanup(record):
    """The phase a released job returns to: its last one before cleanup was pending."""
    if record.get("phase") != "cleanup_pending":
        return record.get("phase")
    for event in reversed(record.get("events", [])):
        if isinstance(event, dict) and event.get("phase") not in {None, "cleanup_pending"}:
            return event["phase"]
    return "completed" if record.get("status") in {"succeeded", "completed_with_gaps"} else record.get("status")


_LAUNCH_BUDGET_FIELDS = ("launch_epoch", "consumed_before_launch", "deadline_epoch")


def _recapturable(config):
    """Whether a job whose original changed in its first freeze stopped where a resumed launch goes
    on: at capture_baseline, with the original's worktree still the tree the job's state head sealed.

    A resumed freeze takes the steps before the one that stopped as done and runs that one again.
    capture_baseline can be run again: it keeps nothing unless it returns (the capture that follows a
    design too: the design's commit is the tree the job sealed when the design ended, and a capture
    under which the original changed drops the design and returns the job to the tree before it).
    design_leaf_tests cannot: a stop between its commit on the original and its end leaves the
    original at a commit the job did not seal. And any capture refuses an
    original that is no longer the sealed tree (job_tools.freeze.original_root): a check that left
    a file in the original's worktree changed it, and would again.

    The step that stopped is the last operation that is no query: a query (a read_state tool)
    answers beside a background capture and may be journaled after the capture's error line, and
    it changes nothing a resumed launch goes on from."""
    from .job_tools import freeze, ledger, lookup, read_journal
    job_dir = Path(config["job_dir"])

    def query(entry):
        spec = lookup(entry.get("tool"))
        return spec is not None and spec.effects == ("read_state",)
    try:
        last = next((entry for entry in reversed(read_journal(job_dir)) if entry.get("kind") == "op"
                     and not query(entry)), {})
        return (last.get("tool") == "capture_baseline" and last.get("status") == "error"
                and freeze._sealed(job_dir / freeze.ORIGINAL) == ledger.head(_progress(config)).get("original"))
    except Exception:  # a journal or a worktree that cannot be read is not that state; asked while a stop is recorded
        return False


def _worker_environment(scheduler=True, settings=None):
    # In particular, HTTP bearer tokens, API keys and runtime authentication
    # variables are not inherited. Codex may use its normal owner HOME setup;
    # nanolize never reads or prints authentication files.
    env = {key: value for key, value in os.environ.items() if key in SYSTEM_ENV}
    if scheduler:
        # What the scheduler's client needs to find its controller (SLURM_CONF, ...) is not on the
        # list: it is no check's and no author's. A worker carries it for the scheduler's commands
        # alone (check_executor.carried); an author's process (scheduler=False) gets nothing of it.
        # ``settings``: the job's check_executor setting, whose client_environment names what else
        # its owner's client needs (check_executor.client_names); the two names alone without it.
        from . import check_executor
        env.update(check_executor.carried(os.environ, check_executor.client_names(settings)))
    env["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
    env["PYTHONNOUSERSITE"] = "1"
    return env


def _runner_argv(value):
    """The owner's fixed author argv (DEFAULT_RUNNER when omitted)."""
    runner = list(DEFAULT_RUNNER) if value is None else value
    if not checks_api.is_argv(runner):
        raise ValueError("runner_argv must be a fixed nonempty argv list")
    from .runners import require_safe_start
    require_safe_start(runner)  # an adapter of nanolize's own must not import from the workspace it starts in
    from . import codex_boundary
    codex_boundary.mode(runner)  # a Codex command whose sandbox mode nanolize would not read is refused here
    return list(runner)


def _max_attempts(value):
    if value is not None and (type(value) is not int or not 1 <= value <= 20):
        raise ValueError("max_attempts must be None or an integer between 1 and 20")
    return value


def _max_behavior_repairs(value):
    """The owner's limit on behavior and delivery repairs, checked: None (no limit) or 0 to 20."""
    if value is not None and (type(value) is not int or not 0 <= value <= 20):
        raise ValueError("max_behavior_repairs must be None or an integer between 0 and 20")
    return value


# The placeholders of an owner's check that name the job's own state (job_tools.Context.paths, and a
# fixed job's feedback).
JOB_PRIVATE = ("{job_dir}", "{plan_path}", "{baseline_path}", "{feedback_path}")


def _owner_checks(checks, name):
    """The owner's own checks of a job (``name``: prepare_checks or candidate_checks), validated.

    One that names a job-private placeholder reaches the job's state, which a check's sandbox
    keeps out of sight (check_sandbox). It has to say that it runs as the account, so that it is
    refused here, when the job is configured, and does not fail hours later for a file it cannot see.

    A preparation recipe's ``inputs`` say which paths its build depends on (job_tools.freeze.declared_inputs):
    one that is no path below the repository's root is refused here, since the job would otherwise take
    the recipe for one that declares nothing, without a word."""
    checks = checks_api._checks(checks) if checks else []
    if name == "prepare_checks":
        from .job_tools.freeze import recipe_input
        for check in checks:
            unreadable = [value for value in check.get("inputs", []) if recipe_input(value) is None]
            if unreadable:
                raise ValueError("prepare_checks check " + repr(check["name"]) + " declares inputs that are no paths "
                                 "below the repository's root: " + ", ".join(map(repr, unreadable[:5])) + ". Name the "
                                 "files and directories its build depends on relative to the root, as "
                                 '"setup.py" or "pkg/ext" (each path as it is: no pattern)')
    from . import check_sandbox
    confined = check_sandbox.kind() is not None  # where no check runs in a sandbox, nothing is out of its sight
    for check in checks:
        named = [mark for mark in JOB_PRIVATE if mark in json.dumps(check)]
        if confined and named and check.get("sandbox") != "none":
            raise ValueError(name + " check " + repr(check["name"]) + " names " + ", ".join(named) + ": the job's own "
                             'state is out of sight of a check that runs in the sandbox. Add "sandbox": "none" to the '
                             "check (it then runs as the account), or leave the placeholder out")
    return checks


# Parallel mode with widen (strategy.parallel, controller-tools-design 16.4.1): what the concurrency settings an
# owner left unset are set to in the job's configuration. check_validation max_workers: the knockout exports
# checked at once (4 otherwise). check_executor
# workers, the checks at once (1 here otherwise), is this machine's CPU quota, at most WIDE_CHECK_WORKERS; it
# stays unset beside the owner's cpus, by which a node's batch already runs as many as it was allocated.
# Sixteen of each (eight before): the checks of one job ran 1.7 times as fast at 16 at once as at 8 and 2.3
# times at 32, where single checks slow down; a batch asks for as many CPUs as it runs checks at once, every
# batch of the job for 4 GB of memory for each of the sixteen (check_executor.SlurmExecutor._memory and
# MEMORY_CHECKS: 64 GB, where every batch asked for 32), and a
# check that fails or varies beside others is run again alone, while one whose first run there took longer than
# the light limit keeps its place and has its lightness asked of a repeat, or of one run alone
# (verification._observed_in_copies), so what runs beside it decides nothing of it.
# check_validation runner_workers, the leaf runner's sessions at once, is not among them: left unset, a test
# design runs one session for each of its targets in every job (leaf_test_design._workers), and the 16 it
# was widened to here would hold a design of more targets back.
WIDENED = {"max_workers": 16}
WIDE_CHECK_WORKERS = 16


def _widens(strategy):
    """Whether a job of the normalized ``strategy`` setting widens its concurrency settings (WIDENED)."""
    mode = strategy.get("parallel")
    return bool(mode and mode.get("enabled") is True and mode.get("widen") is True)


def _freeze_wide(config):
    """Whether the job of ``config`` runs its freeze the wider way (parallel mode with widen): the files of a
    test design are tried as their designers end and are not tried once more together before they are
    committed (leaf_test_design.design_tests: waves, together), and the capture that the settling of what the
    job cannot verify owes takes the observation it has where the settling kept every capability
    (job_tools.freeze: rebound). ``widen`` false keeps the freeze as it was."""
    return _widens(config.get("strategy") or {})


def _wide_executor(executor, wide=True):
    """The normalized check_executor setting ``executor``; for a job that widens (``wide``, WIDENED) its
    workers are this machine's CPU quota (check_executor.cpu_quota), at most WIDE_CHECK_WORKERS, unless
    its owner set workers or cpus."""
    if not wide or "workers" in executor or "cpus" in executor:
        return executor
    from .check_executor import cpu_quota
    return {**executor, "workers": min(cpu_quota(), WIDE_CHECK_WORKERS)}


def _installation_checks(checks):
    """Owner-authorized installation checks; each starts with {python}, the fresh interpreter, or
    with {node} or {npm} or with {cargo} (workflow.INSTALLATION_PROGRAMS)."""
    checks = [] if checks is None or checks == [] else checks_api._checks(checks)
    workflow.require_installation_programs(checks)
    return checks


def _require_readable(plan):
    """Refuse a selection whose run uses a file of the original that could not be read or parsed
    (capabilities.held_findings), by the file's name and with why the selection uses it
    (capabilities.selection_use): what clears the refusal differs with that, and leaving a
    capability out clears it only for a file of a capability, a carried one among them: since a
    carried file goes with its capability's selection, the sentence for the review's page no
    longer calls such a file "used by every selection" (it said that of every carried file). A
    file like that which the selection does not use refuses nothing: the review's receipt names it."""
    held = held_findings(plan)
    if not held:
        return
    use = selection_use(plan)
    uses = [use(item) or ("tree", []) for item in held]
    more = "" if len(held) <= 5 else "; and %d more" % (len(held) - 5)
    said = [item["message"] + (" (" + USES[why] + ", ".join(capabilities) + ")" if why in USES else "")
            for item, (why, capabilities) in zip(held[:5], uses)]
    leave = sorted({key for _, capabilities in uses for key in capabilities})
    fixed = sum(1 for _, capabilities in uses if not capabilities)

    def count(number):
        return "%d file%s" % (number, "" if number == 1 else "s")

    public = ("This selection cannot start a job: it uses " + count(len(held)) + " of the original that nanolize "
              "could not read or parse.")
    if leave:
        public += (" " + count(len(held) - fixed) + " belong" + ("s" if len(held) - fixed == 1 else "")
                   + " to capabilities the selection keeps: leave those out (" + ", ".join(leave[:10])
                   + ("" if len(leave) <= 10 else " and %d more" % (len(leave) - 10)) + ").")
    if fixed:
        public += (" " + count(fixed) + (" is" if fixed == 1 else " are") + " used by every selection: the owner "
                   "of the review has to repair " + ("it" if fixed == 1 else "them") + " in the original.")
    # A Python file is parsed by the interpreter that runs nanolize: one written for a newer Python reads as a
    # SyntaxError here although nothing is wrong with the original. Said where it can be the case, with the
    # version that read, so that nobody repairs a sound file.
    newer = any(" SyntaxError" in item["message"] and item["message"].startswith("Python analysis unavailable")
                for item in held)
    raise SelectionUnreadable(
        "The selection uses files of the original that nanolize could not read or parse: " + "; ".join(said) + more
        + ". Repair them in the original and commit, or do what is said of each"
        + (PARSED_BY % sys.version_info[:2] if newer else ""), public)


class ExecutionController:
    _scope_check = None  # a controller loaded for a saved job (from_saved) submits nothing
    _findings = None  # what the review's snapshot of the original was incomplete for (the plan's ``findings``)
    inventory_notes = ()  # what the review's snapshot of the original only noted (repository.note_lines)

    def __init__(
        self,
        root,
        manifest,
        state_root,
        base_ref="HEAD",
        runner_argv=None,
        allow_execution=False,
        prepare_checks=None,
        publish_remote=None,
        candidate_checks=None,
        max_attempts=None,
        job_timeout=None,
        runner_timeout=None,
        execution_backend=None,
        installation_checks=None,
        installation_python=None,
        mode="rewrite",
        retain_percent=50,
        report_repository=None,
        report_branch="gh-pages",
        max_optimization_attempts=DEFAULT_MAX_OPTIMIZATION_ATTEMPTS,
        scope_preset="core",
        locked=None,
        check_validation=None,
        strategy="controller",
        controller_policy=None,
        check_executor=None,
        known_unstable_checks=None,
        max_total_tokens=None,
        carry=None,
        original_overlap=None,
        runner_trial=False,
        original_replay=None,
        performance=None,
        pair=None,
        max_behavior_repairs=DEFAULT_MAX_BEHAVIOR_REPAIRS,
        scope_check=None,
    ):
        # What this review was made with, but for its manifest: the same review is made again from it with
        # capabilities its owner keeps as the original's on its page (keeping).
        self._made_with = {name: value for name, value in locals().items() if name not in ("self", "manifest")}
        self._kept = {}
        if report_repository is not None:
            from .report_publication import validate_report_publication
            validate_report_publication(report_repository, report_branch)
        # The scope check of each submission, when the review asks for one: its switch (report or block) and
        # the structure index it reads (scope_check.review_setting). A controller that is given none, as from
        # the command line or a test, makes no check and refuses nothing for it. It is no part of a job's
        # configuration: what a job keeps of it is its own record of the check (scope-check.json).
        from .scope_check import review_setting
        self._scope_check = review_setting(scope_check)
        self.root = Path(root).expanduser().resolve(strict=True)
        self.state_root = Path(state_root).expanduser().resolve()
        if self.state_root.is_relative_to(self.root):
            raise ValueError("Execution state must be outside the original repository")
        if (
            not isinstance(base_ref, str)
            or not base_ref
            or "\x00" in base_ref
            or base_ref.startswith("-")
        ):
            raise ValueError("base_ref must identify an owner-configured Git revision")
        base = _text_git(
            self.root, "rev-parse", "--verify", "--end-of-options", base_ref + "^{commit}"
        )
        project_subdir = os.fsdecode(_git(self.root, "rev-parse", "--show-prefix").stdout).removesuffix("\n")
        checkout = checkout_root(self.root, project_subdir)
        if self.state_root.is_relative_to(checkout):
            raise ValueError("Execution state must be outside the original repository")
        taken = []
        original = _identity(self.root, taken)
        # What stops every review, before anything else is read. The reasons are those of the snapshot the
        # refusal is decided on: one read without the analysis would have none to give where a file that
        # does not parse is the only reason. A finding about one file that stops only a selection using
        # that file is decided once the selection is planned (_require_readable).
        stopped = stops_every_reader(taken[0])
        if stopped:
            raise ValueError("The original checkout must be complete and checked out at base_ref; "
                             "its snapshot is incomplete: " + "; ".join(item["message"] for item in stopped[:5])
                             + ("" if len(stopped) <= 5 else "; and %d more" % (len(stopped) - 5)))
        # What the snapshot noted and did not stop for, for the review's receipt and its page.
        self.inventory_notes = note_lines(taken[0])
        if original["head"] != base:
            raise ValueError("The original checkout must be complete and checked out at base_ref")
        if _git(checkout, "diff", "--quiet", "--no-ext-diff", base, "--", check=False).returncode:
            raise ValueError("The original tracked checkout must be clean")
        tracked = set(_git(self.root, "ls-files", "-z").stdout.decode().split("\0"))
        supplied = _read(manifest) if isinstance(manifest, (str, Path)) else copy.deepcopy(manifest)
        # Before the general refusal, which names no file; and the only one for a file that an ignore
        # rule matches, which the snapshot does not monitor and Git does not list.
        from .graph_contract import require_recovered_files
        require_recovered_files(self.root, supplied, tracked)
        if set(original["monitored"]) - tracked:
            raise ValueError(
                "Original source, tests and dependencies must be committed before execution"
            )
        if carry:
            # Files the owner has the verifier carry into every candidate, with the manifest's own (its ``carry``).
            if not isinstance(carry, (list, tuple)) or not all(isinstance(name, str) for name in carry):
                raise ValueError("carry lists relative file paths of the original")
            supplied["carry"] = sorted(set(supplied.get("carry") or []) | set(carry))
        mode = normalize_mode(mode)
        # ``locked``: the capabilities the review opens with beside its preset's (what a scope check's closing or
        # a trial's scope made its host keep). The review's own plan, its receipt's scope check and readiness
        # audit, and a submission that names no selection are then of that selection, as the host's plan was.
        self._plan = plan_capabilities(self.root, supplied, retain_percent=retain_percent, locked=locked or None,
                                       mode="rewrite", scope_policy="explicit", scope_preset=scope_preset)
        _require_readable(self._plan)
        # What every selection of this review is decided by (submit), and what the selection the review
        # opens with does not use, said with the notes.
        self._findings = self._plan.get("findings")
        self.inventory_notes = [*self.inventory_notes, *unused_lines(self._plan)]
        require_reviewed_understanding(self._plan["manifest"])
        # What the manifest declares for its checks outside the repository (capabilities.CHECK_DIRECTORIES) is
        # shown to the code under test, and a cache directory is written by it: neither is, holds or lies in
        # the jobs' state, which every check is kept from (the plan said as much of the repository).
        from .capabilities import CHECK_DIRECTORIES
        for field in CHECK_DIRECTORIES:
            for name in self._plan["manifest"].get(field) or ():
                if Path(name).is_relative_to(self.state_root) or self.state_root.is_relative_to(name):
                    raise ValueError("Manifest " + field + " names a directory inside the execution state or "
                                     "around it: " + name)
        for entry in self._plan["manifest"].get("dependency_directories") or ():  # as for the two above (dependencies)
            if Path(entry["directory"]).is_relative_to(self.state_root) or self.state_root.is_relative_to(entry["directory"]):
                raise ValueError("Manifest dependency_directories names a directory inside the execution state or "
                                 "around it: " + entry["directory"])
        # A limit the owner did not name follows the size of what is rewritten (default_budgets).
        sized = default_budgets(self._plan["size_measurement"]["total_tokens"])
        job_timeout = sized["job_timeout"] if job_timeout is None else job_timeout
        runner_timeout = sized["runner_timeout"] if runner_timeout is None else runner_timeout
        runner = _runner_argv(runner_argv)
        if publish_remote is not None:
            if not isinstance(publish_remote, str) or not re.fullmatch(
                r"[A-Za-z0-9][A-Za-z0-9._/-]*", publish_remote
            ):
                raise ValueError("publish_remote must be an owner-authorized remote name")
            if publish_remote not in _text_git(self.root, "remote").splitlines():
                raise ValueError("The authorized publishing remote does not exist")
        remote_fingerprint = (
            hashlib.sha256(
                _text_git(
                    self.root, "remote", "get-url", "--push", "--all", publish_remote
                ).encode()
            ).hexdigest()
            if publish_remote
            else None
        )
        common = _text_git(self.root, "rev-parse", "--git-common-dir")
        common = (self.root / common).resolve()
        # What is private beside the original, settled now and kept with every job of the review: the folder
        # its user works in, where the original is the run's input worktree, and the Git directory its
        # objects live in, where that is not the original's own (codex_boundary.repository_of).
        from .codex_boundary import repository_of
        beside = repository_of(self.root)
        if project_subdir:
            beside = list(dict.fromkeys([str(checkout), *beside]))
        _max_attempts(max_attempts)
        if type(max_optimization_attempts) is not int or not 0 <= max_optimization_attempts <= 20:
            raise ValueError("max_optimization_attempts must be an integer between 0 and 20")
        declared_installation = _installation_checks(installation_checks)
        if installation_python is not None and (
            not isinstance(installation_python, str) or not installation_python or "\x00" in installation_python
        ):
            raise ValueError("installation_python must identify an explicit interpreter")
        backend_config = normalize_backend(execution_backend)
        from .check_executor import normalize as normalize_check_executor
        from .strategies import normalize as normalize_strategy
        strategy_config = normalize_strategy(strategy, controller_policy, runner, _budget(job_timeout, "job_timeout"))
        # Parallel mode with widen: the concurrency settings its owner left unset take wider defaults, which the
        # job's configuration holds (WIDENED). A job without it is configured as it always was.
        wide = _widens(strategy_config)
        if backend_config["kind"] == "slurm":
            shared = Path(backend_config["shared_root"])
            if not self.root.is_relative_to(shared) or not self.state_root.is_relative_to(shared):
                raise ValueError("Slurm source and private state must be inside shared_root")
        self.allow_execution = allow_execution
        self._workers = {}
        self._backend = make_backend(backend_config)
        self._config = {
            "root": str(self.root),
            **({"project_subdir": project_subdir} if project_subdir else {}),
            **({"original_repository": beside} if beside else {}),
            "base_commit": base,
            "manifest": self._plan["manifest"],
            "size_measurement": self._plan["size_measurement"],
            "size_target_policy": self._plan["source_budget"]["policy"],
            "original": original,
            "runner_argv": runner,
            "prepare_checks": _owner_checks(prepare_checks, "prepare_checks"),
            "candidate_checks": _owner_checks(candidate_checks, "candidate_checks"),
            "installation_checks": declared_installation,
            "installation_python": installation_python,
            "mode": mode,
            "scope_policy": "explicit",
            "retain_percent": retain_percent,
            "publish_remote": publish_remote,
            "report_repository": report_repository,
            "report_branch": report_branch,
            "publish_remote_sha256": remote_fingerprint,
            "active_lock": str(common / "nanolize-execution.lock"),
            "max_attempts": max_attempts,
            "max_optimization_attempts": max_optimization_attempts,
            "job_timeout": _budget(job_timeout, "job_timeout"),
            "runner_timeout": _budget(runner_timeout, "runner_timeout"),
            "execution_backend": backend_config,
            "operation_contract_digest": _operation_digest(),
            # Where the job's checks run: a compute node when one can be used, else here (check_executor).
            "check_executor": _wide_executor(normalize_check_executor(check_executor), wide),
        }
        if _max_behavior_repairs(max_behavior_repairs) != DEFAULT_MAX_BEHAVIOR_REPAIRS:
            # The behavior and delivery repairs a job may spend (None: no limit). The key is kept only for a
            # job whose owner names another number than the default: one that does not name it, as every job
            # made before the setting, has the default (repair_policy.behavior_repair_limit).
            self._config["max_behavior_repairs"] = max_behavior_repairs
        if max_total_tokens is not None:  # the tokens authors and controller may report before author calls end
            if type(max_total_tokens) is not int or not 1 <= max_total_tokens <= 10 ** 12:
                raise ValueError("max_total_tokens must be an integer from 1 to 1000000000000")
            self._config["max_total_tokens"] = max_total_tokens
        if known_unstable_checks:  # checks whose changing verdict on unchanged code is no acceptance gap
            self._config["known_unstable_checks"] = self._check_names(known_unstable_checks, self._config)
        if original_overlap is not None:
            # What authors write is compared with the original function by function. A job whose owner
            # says nothing here runs under "auto": silent until drafts are over a limit, then told to the
            # agents in numbers and one save refused (original_overlap).
            from .original_overlap import normalize as normalize_overlap
            self._config["original_overlap"] = normalize_overlap(original_overlap)
        if original_replay is not None:
            # After a delivery the original tests that the conversion left out of acceptance are replayed
            # on the delivered code, as a measure (original_replay). An owner switches that off here or
            # sets what one test file's run may take; a job whose owner says nothing replays.
            from .original_replay import validated as validated_replay
            self._config["original_replay"] = validated_replay(original_replay)
        # Performance acceptance holds the rewritten project to the original's speed as well
        # (performance). The key is kept only for a job whose owner turns it on: one whose owner
        # says nothing, or says off, keeps the configuration it always had.
        from .performance import normalize as normalized_performance
        measured = normalized_performance(performance)
        if measured is not None:
            # What the project declares about its performance (the setting's claims) is held against what is
            # reviewed, now: a claim whose quoted words the reviewed commit's file does not hold, or that names
            # a capability the plan has not, is refused with its id, and none is dropped in silence.
            from .performance_claims import require as require_claims
            from .performance_commands import declared as declared_commands
            require_claims(self.root, base, [node["id"] for node in self._plan["capabilities"]], measured["claims"],
                           [row["id"] for row in declared_commands(self._plan.get("manifest"))])
            self._config["performance"] = measured
        if type(runner_trial) is not bool:
            raise ValueError("runner_trial must be true or false")
        if runner_trial:
            # The job's first step tries its runners with one small call each (runner_trial.at_job_start).
            # A job whose owner did not ask keeps the configuration it always had.
            self._config["runner_trial"] = True
        if strategy_config["name"] != "fixed":  # fixed jobs keep the configuration they always had
            self._config["strategy"] = strategy_config
        from . import pair as pairs
        if pairs.setting(pair) is not None:
            # Two jobs (a main job and a draft job on a second clone, nanolize.pair) where the owner says on;
            # one job where the owner says off or nothing. A job whose owner says nothing keeps the
            # configuration it always had.
            if pair == "on" and strategy_config["name"] == "fixed":
                raise ValueError("pair on needs strategy controller: a fixed job writes in its one workspace and "
                                 "imports nothing")
            if pair == "on":
                # Said when the review starts, not at each submission: a scheduler that is installed and
                # gives the main job's checks no node. Where none is installed the two jobs are made on this
                # machine (a local pair: _second), so there is nothing to refuse.
                from . import check_executor as executors
                found = executors.detect(self._config["check_executor"], [self.state_root, self.root])
                if found["kind"] != "slurm" and not pairs.local_possible():
                    raise ValueError("pair on needs a compute node for the main job's checks, and none can be used ("
                                     + public_reason(str(found.get("reason"))) + "). Two jobs share one machine "
                                     "only where none of the scheduler's commands is on this server's PATH")
            self._config[pairs.SETTING] = pair
        from .leaf_test_validity import JOB_KNOCKOUT_SCOPE, sized_budget, upstream_base, validate_policy
        policy = validate_policy(check_validation)
        from .performance import held as holds_performance
        if holds_performance(self._config) and (policy is None or not policy["design"]):
            # Said when the review starts: a job would otherwise be measured on nothing, in silence. Not where
            # the project declares no performance: no benchmark is written for it, so nothing needs the design,
            # and such a review starts wherever one without the option does.
            raise ValueError("performance needs the leaf test design (check_validation design true): its benchmarks "
                             "are written by the test designers")
        if policy is not None and wide and "max_workers" not in check_validation:  # what its owner left unset
            policy["max_workers"] = WIDENED["max_workers"]
        if policy is not None:
            if "knockout_scope" not in check_validation:
                # A job knocks each leaf out against the checks that declare it, unless its owner asks for every pair.
                policy["knockout_scope"] = JOB_KNOCKOUT_SCOPE
            sized = sized_budget(self._plan, self._config["job_timeout"])
            if "budget_seconds" not in check_validation:
                # The freeze steps' time follows the size of what they freeze when the owner names none.
                policy["budget_seconds"] = sized["budget_seconds"]
            # What the freeze steps are expected to cost, kept with the job and shown to the owner
            # before a job is submitted (freeze_note): the review page's planning notes.
            from .leaf_test_design import freeze_estimate
            self._config["freeze_estimate"] = freeze_estimate(self.root, self._plan, policy, sized,
                                                              performance=self._config.get("performance"))
        if policy is not None:  # None or False: validation off
            if policy["provenance_ref"] is None:
                policy["provenance_ref"] = upstream_base(self.root)  # frozen with the job, from the reviewed checkout
            self._config["check_validation"] = policy
        self._profile = records.digest(self._config)

    @property
    def operation_contract_digest(self):
        return self._config["operation_contract_digest"]

    kept = ()  # the capabilities this review keeps as the original's by its owner's choice on its page (keeping)

    def keeping(self, names):
        """This review with the capabilities ``names`` kept as the original's code: what its owner
        ticks on its page, where a host names paths after ``carry=`` before the review starts.

        It is the review made again, with everything it was made with, on the manifest that carries
        those capabilities' files (capabilities.owner_keeps): its plan, its sizes, its audits and the
        jobs it starts are those of a review that was started with that manifest, so a job reads
        nothing of the choice but its own manifest, and every step of it goes as with ``carry=``.
        This review itself for no name, and where the names add nothing to what it carries (groups
        that map no file, capabilities it carries already). The last few are kept, since a page
        submits one selection more than once (a refusal that asks for a reason, a repeated key).
        Its profile is its own: who holds this review holds it with its profiles (the review
        service's record, execution_server.ReviewServer.keeping)."""
        from .capabilities import owner_keeps
        from .modes import carried_names
        names = tuple(carried_names({"carried": list(names)}))
        if not names or self._plan is None:
            return self
        manifest = owner_keeps(self._plan, list(names))
        if manifest == self._plan["manifest"]:
            return self
        if names not in self._kept:
            made = type(self)(manifest=manifest, **self._made_with)
            made.kept = names
            self._kept = {**dict(list(self._kept.items())[-3:]), names: made}
        return self._kept[names]

    @classmethod
    def from_saved(cls, state_root, job_id, *, allow_execution=False):
        """Load owner-private configuration for control, even if source has changed.

        Resume performs the stricter source/checkpoint checks separately. Status
        and cancellation must remain possible after a caller edits the source.
        """
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("Invalid job ID")
        state = Path(state_root).expanduser().resolve()
        directory = state / "jobs" / job_id
        config = _read(directory / "config.json")
        if Path(config["job_dir"]).resolve() != directory or config.get("job_id") != job_id:
            raise ValueError("Job configuration belongs to another state directory")
        # Reviews of one state root may differ (say, after a corrected manifest); each job
        # carries its owner's profile, and callers check it against their review.
        profile = config.get("owner_profile")
        self = cls.__new__(cls)
        self.root, self.state_root = Path(config["root"]), state
        self.allow_execution, self._workers, self._profile = allow_execution, {}, profile
        from . import pair as pairs

        def owners(saved):
            """What the owner configured, of a job's saved configuration: without what a job adds to it."""
            kept = {k: v for k, v in saved.items() if k not in {
                "job_id", "branch", "selection", "job_dir", "execution_authorized", "owner_profile",
                "created_epoch", "runtime", "launch_owner", "launch_generation", "job_timeout_owner",
                "max_total_tokens_owner", "deliver_at_budget", "exclude_unrunnable_checks", pairs.KEY, "scratch",
                "unselected_gpu_checks", *_LAUNCH_BUDGET_FIELDS}}
            # A resume added to the budget (_extension): the profile is of what the owner configured.
            for key in ("job_timeout", "max_total_tokens"):
                if key + "_owner" in saved:
                    kept[key] = saved[key + "_owner"]
            return kept

        self._config = owners(config)
        if pairs.role(config) == "draft":
            # A draft job is its owner's job too: it carries its main job's owner profile, so the review that
            # owns the main job controls both. What it runs under is not the owner's configuration but what
            # follows from it for a draft job (pair.draft_config), so it is held to exactly that: its main
            # job's saved configuration must be the owner's, and this job's what is made from it on its clone.
            try:
                reviewed = owners(_read(Path(config[pairs.KEY]["partner_job_dir"]) / "config.json"))
                # Its repository is a second clone inside this state and its lock that clone's own: what
                # follows from the main job's configuration is made on those and nowhere else.
                clone = Path(config["root"]).resolve()
                placed = ((state / pairs.CLONES).resolve() in clone.parents
                          and Path(config["active_lock"]).resolve() == clone / ".git" / "nanolize-execution.lock")
                # A pair that a version with the task assessment started holds that version's settings in
                # both configurations, switched off in the draft job's. No job reads them, and such a pair
                # must stay its owner's to read, stop and remove by its ids: the key is left out of the
                # comparison on both sides.
                made = pairs.draft_config(reviewed, config["root"], config["active_lock"])
                same = (placed and records.digest(reviewed) == profile and all(
                    self._config.get(key) == made.get(key) for key in {*self._config, *made} - {"task_effort"}))
            except (OSError, ValueError, KeyError, TypeError):
                same = False
            if not same:
                raise ValueError("Saved owner configuration changed")
        elif records.digest(self._config) != profile:
            raise ValueError("Saved owner configuration changed")
        self._plan = None
        self._backend = make_backend(self._config["execution_backend"])
        return self

    @property
    def plan(self):
        """Owner-only reviewed plan; the HTTP adapter must sanitize it for publication."""
        return copy.deepcopy(self._plan)

    @property
    def budget_note(self):
        """One line for the owner before a job is submitted: the time limits of this job and whether
        they are the default for the original's size or the owner's own (budget_note)."""
        return budget_note(self._plan["size_measurement"]["total_tokens"], self._config["job_timeout"],
                           self._config["runner_timeout"])

    @property
    def freeze_note(self):
        """One line for the owner before a job is submitted: what the freeze steps are expected to
        cost (leaf_test_design.freeze_estimate); None when leaf test validation is off."""
        from .leaf_test_design import freeze_note
        return freeze_note(self._config.get("freeze_estimate"))

    def _require_measurable(self):
        """Refuse a job on an original with files nobody can measure. The review itself starts (its
        owner sees the plan and its warnings); a job would run its authors and comparisons and
        then end with its size unverified, so it is refused here, before anything is spent, with
        the files and what to do about them."""
        from .code_size import unmeasured_refusal
        refusal = unmeasured_refusal(self._plan["size_measurement"])  # what the plan's answer and the receipt said
        if refusal:
            raise ValueError(refusal)

    def _scope_checked(self, planned, reason, snapshot=None):
        """The scope check of the selection ``planned`` as a submission makes it, when this review
        asked for one: {"report", "mode", "blocking", "decision", "reason"?} (scope_check.decide), or
        None for a review that asked for none. Under the switch block a selection that holds what
        the check refuses raises scope_check.ScopeBlocked, unless ``reason`` is the submission's
        written reason. A check that cannot be made refuses nothing and is recorded as such.
        ``snapshot``: the one the submission has just compared the tree with its original by; the
        check then reads the tree no second time."""
        from . import scope_check
        reason = scope_check.written_reason(reason)
        if self._scope_check is None:
            return None
        report = scope_check.checked(self.root, planned, self._scope_check["index"], snapshot=snapshot)
        return {"report": report, **scope_check.decide(report, self._scope_check["mode"], reason)}

    def kept_names_checked(self, selection, reason=None):
        """A page's selection that keeps capabilities as the original's (its ``carried``), checked
        for what their files name of what it drops (kept_names) before this review is made again
        on the manifest that carries them (keeping): KeptNamesDropped where they name such code
        and the submission has no written ``reason``. None for a selection that keeps none so,
        and for one of another manifest (submit says what is wrong with that one).

        The job's own gate (submit) makes the same check of the selection it starts, with the
        manifest that carries the capabilities; this one is the same answer sooner, since making
        a review again reads the whole original and can take longer than a page waits."""
        from . import kept_names
        from .modes import carried_names
        names = carried_names(selection)
        if not names or self._plan is None or selection.get("manifest_sha256") != self._plan["manifest_sha256"]:
            return None
        planned = _plan_from_inventory(
            self.root, self._config["manifest"], self._config["original"]["inventory"], git_head=self._config["base_commit"],
            retain_percent=selection["retain_percent"], locked=selection["locked"], excluded=selection["excluded"],
            mode="rewrite", scope_policy="explicit", size_measurement=self._config["size_measurement"],
            size_target_policy=self._config["size_target_policy"], findings=self._findings)
        return kept_names.submitted(self.root, planned, reason, carried=names)

    def submit(self, selection, idempotency_key, operation_contract_digest=None, scope_reason=None):
        """Start the job of ``selection``. ``scope_reason``: the written reason of a submission whose
        selection the scope check would refuse (_scope_checked), or whose kept code names code that
        it drops (kept_names). A review that makes the scope check keeps it with the job; a review
        that asked for none (the command line's) makes none. The check of what kept code names is
        made by every review, and a job that starts with its findings keeps them and the reason."""
        checks_api._require_execution(self.allow_execution)
        self._require_measurable()
        if operation_contract_digest is not None and operation_contract_digest != self.operation_contract_digest:
            raise IdempotencyConflict("Operation contract changed; refresh this review")
        if self.operation_contract_digest != _operation_digest():
            raise IdempotencyConflict("The running tool contract changed; restart this review")
        mode = validate_selection(selection)  # schema 3 only
        if selection["manifest_sha256"] != self._plan["manifest_sha256"]:
            raise ValueError("Selection manifest hash does not match the owner's fixed review")
        if not isinstance(selection["locked"], list) or not isinstance(selection["excluded"], list):
            raise ValueError("Selection locked and excluded fields must be lists")
        if (
            not isinstance(idempotency_key, str)
            or not 1 <= len(idempotency_key) <= 200
            or any(ord(char) < 33 or ord(char) > 126 for char in idempotency_key)
        ):
            raise ValueError("Idempotency-Key must be bounded printable ASCII without whitespace")
        planned = _plan_from_inventory(
            self.root,
            self._config["manifest"],
            self._config["original"]["inventory"],
            git_head=self._config["base_commit"],
            retain_percent=selection["retain_percent"],
            locked=selection["locked"],
            excluded=selection["excluded"],
            mode=mode,
            scope_policy="explicit",
            size_measurement=self._config["size_measurement"],
            size_target_policy=self._config["size_target_policy"],
            findings=self._findings,
        )
        _require_readable(planned)
        chosen = {
            "schema_version": 3,
            "manifest_sha256": planned["manifest_sha256"],
            "retain_percent": float(planned["retain_percent"]),
            "locked": planned["locked"],
            "excluded": planned["excluded"],
        }
        # Validate the semantic handoff before creating a job or a branch.
        rewrite.contract(planned)
        fingerprint = records.digest(chosen)
        self.state_root.mkdir(mode=0o700, parents=True, exist_ok=True)
        with _lock(self.state_root / "registry.lock"):
            key = hashlib.sha256(idempotency_key.encode()).hexdigest()
            registration = self.state_root / "keys" / (key + ".json")
            if registration.exists():
                previous = _read(registration)
                if previous["selection_sha256"] != fingerprint:
                    raise IdempotencyConflict("Idempotency-Key already refers to another selection")
                return self.with_ways(self.status(previous["job_id"]))
            taken = []  # the snapshot the tree is compared with its original by, for the scope check below
            _original(self._config, taken)
            from .execution_readiness import require_execution_readiness
            from .leaf_test_validity import exempted
            # A controller job audits readiness: incomplete coverage is a gap it reports, and so is an input
            # that this checkout lacks before any preparation has run. What stops the capture of its baseline
            # in every worktree of the commit, or the seal of its contract, is none, and refuses it like any job.
            readiness = require_execution_readiness(
                self.root, planned, require_behavior_checks=True,
                exempted=exempted(self._config.get("check_validation")),
                policy=self._config.get("check_validation"),
                advisory=self._config.get("strategy", {}).get("name") == "controller",
            )
            # After the audit, whose refusal says what no reason lets through, and before any job exists.
            scope = self._scope_checked(planned, scope_reason, taken[0] if taken else None)
            # What the kept code of this selection names of what it drops (kept_names): a file that is kept as
            # the original's is never edited, so a build script that lists the packages of dropped capabilities
            # delivers a result that does not install. It needs no index, so every review makes it; it holds a
            # submission back as a finding of the scope check does, and the same written reason starts it.
            from . import kept_names
            named = kept_names.submitted(self.root, planned, scope_reason)
            # What the review's receipt named when it started, for the selection it opened with: a job that
            # would skip its test design in silence (also one whose leaves without a check wait for designers
            # that have no runner: that was a refusal of its own here, in other words than the receipt's), one
            # that nothing could ever verify, and one that would deliver as if its speed had been held
            # (submission_refusals). The first is said, in the receipt's words.
            refusals = submission_refusals(self._config, planned, self.root)
            if refusals:
                raise SubmissionRefused(refusals[0])
            # How each of the project's performance claims will be measured in the selection that is submitted,
            # or why not (performance_claims.ways of this plan): the answer of this submission, kept with the job,
            # which holds every claim to it. The review's receipt said the same of the selection it opened with;
            # where the two differ (the page's user changed the tree, the submission named another scope), the
            # job says so in an event of its own.
            from . import performance, performance_claims
            ways_said = performance_claims.review_ways(self._config, planned)
            ways_differ = performance_claims.differing(performance_claims.review_ways(self._config, self._plan), ways_said)
            job_id = uuid.uuid4().hex
            job_dir = self.state_root / "jobs" / job_id
            paths = rewrite.runner_paths(job_dir / "authoring")  # as _run_runner sees them
            argv = _replace(self._config["runner_argv"], paths)
            if _runner_argv_exposes(argv, {**self._config, "job_dir": str(job_dir)}, paths["worktree"]):
                raise RunnerArgvRefused("Rewrite runner argv must not expose original or verifier workspace paths")
            if not shutil.which(argv[0]):
                raise RunnerArgvRefused("Rewrite runner executable not found: " + argv[0])
            branch = job_branch(argv, job_id)
            # Git keeps a branch as a file named after it: one called claude (or codex) stands where the
            # directory of the job's branch has to be. Said now, not when the worktree is added.
            taken = branch.split("/", 1)[0]
            if _git(self.root, "show-ref", "--verify", "--quiet", "refs/heads/" + taken, check=False).returncode == 0:
                raise ValueError(f"The repository has a branch named {taken}, so Git cannot hold the job's branch "
                                 f"{taken}/nanolize-<job id> beside it; rename that branch first")
            # One job, or two (nanolize.pair): the second clone of a pair is made now, before any job exists,
            # so an owner who asked for two jobs that cannot be had is refused before there is one.
            from . import check_executor, pair
            # The manifest's checks that declare GPUs and that this selection retires with their capabilities:
            # they never run in the job, so no job is stopped, and no pair refused, over them.
            unselected = _unselected_gpu_checks(self._config, planned)
            second = self._second(planned, unselected)
            try:
                draft_id = uuid.uuid4().hex if second is not None else None
                clone = second["clone"] if second is not None else None
                from . import confinement
                # Where each job makes the temporary trees of its checks, settled now for every later launch and
                # call by hand, whatever temporary directory their own processes have (confinement.scratch_of).
                trees = lambda identity: {"scratch": str(confinement.scratch_of(identity))} if confinement.scratch_of(
                    identity) is not None else {}
                job_dir.mkdir(mode=0o700, parents=True)
                queued = [{"phase": "queued", "message": "Selection accepted; waiting for an execution slot.",
                           "time": _now()}]
                if second is not None:
                    # A local pair says so first (local_pair_said), with what keeps its sessions' processes apart.
                    more, codes = local_pair_said(second["here"]) if second["here"] else ("", [])
                    queued.append({"phase": "queued", "time": _now(), "codes": ["pair_started", *codes],
                                   "message": "This run is two jobs: this one freezes the contract and verifies, and a "
                                              "draft job (" + draft_id + ") writes the first implementation meanwhile "
                                              "on a second clone. This job imports it after its seal."
                                              + (" " + more if more else "")})
                if scope is not None and scope["decision"] in {"reported", "waived", "unavailable"}:
                    from . import scope_check
                    # In counts, for whoever follows the job: what the check holds against this selection and
                    # why the job started all the same, or that the check could not be made (so that nobody
                    # takes the job for a checked one). The findings and the reason stay in the job's record.
                    queued.append({"phase": "queued", "time": _now(), "codes": ["scope_check_" + scope["decision"]],
                                   "message": scope_check.started_anyway(scope)})
                if named is not None:
                    # In counts and labels, for whoever follows the job; the files and lines stay in its record.
                    queued.append({"phase": "queued", "time": _now(), "codes": ["kept_names_" + named["decision"]],
                                   "message": kept_names.started_anyway(named, kept_names.labels_of(planned))})
                from .capabilities import listed_but_selected, listed_selected_said
                if ways_differ:
                    queued.append({"phase": "queued", "time": _now(), "codes": ["performance_ways_differ"],
                                   "message": performance_claims.differing_said(ways_differ, len(ways_said))})
                if ways_said:
                    performance.write_ways(job_dir, ways_said)
                listed = listed_but_selected(planned)
                if listed:
                    # The manifest says that these are not in this edition, and the selection keeps them: said, so
                    # that nobody reads the manifest's list as what the job left out.
                    queued.append({"phase": "queued", "time": _now(), "codes": ["dropped_capability_selected"],
                                   "message": listed_selected_said(listed)})
                public = {
                    "job_id": job_id,
                    "status": "queued",
                    "phase": "queued",
                    "branch": branch,
                    "status_url": "/api/jobs/" + job_id,
                    "events": queued,
                    "attempt": 0,
                    "max_attempts": self._config["max_attempts"],
                    "repair_policy": _repair_mode(self._config),
                    "cleanup_pending": False,
                    "operation_contract_digest": self.operation_contract_digest,
                    "mode": mode,
                    **({"pair": {"role": "main", "partner_job_id": draft_id, **second["here"]}}
                       if second is not None else {}),
                }
                _save(job_dir / "public.json", public)
                config = {
                    **self._config,
                    "job_id": job_id,
                    "branch": branch,
                    "selection": chosen,
                    "job_dir": str(job_dir),
                    "execution_authorized": True,
                    "owner_profile": self._profile,
                    "created_epoch": time.time(),
                    "runtime": runtime.identity(),  # A resume must run the same code (see _other_runtime).
                    **trees(job_id),
                    **({check_executor.UNSELECTED: unselected} if unselected else {}),
                    **({pair.KEY: {"role": "main", "partner_job_id": draft_id,
                                   "partner_job_dir": str(self.state_root / "jobs" / draft_id),
                                   "partner_root": str(clone),
                                   **{"partner_" + key: value for key, value in trees(draft_id).items()},
                                   **second["here"]}}  # a local pair: its place and how its sessions' processes are kept apart
                       if second is not None else {}),
                }
                _save(job_dir / "config.json", config)
                _save(job_dir / "execution-readiness.json", readiness)
                if scope is not None:
                    from . import scope_check
                    # The check as this submission made it, with the audits of the jobs it starts.
                    advisory = self._config.get("strategy", {}).get("name") == "controller"
                    _save(job_dir / scope_check.JOB_RECORD, {**scope, "report": scope_check.with_readiness(
                        scope["report"], scope_check.audited(readiness, second and second["readiness"], advisory))})
                if named is not None:
                    _save(job_dir / kept_names.JOB_RECORD, named)
                _save(registration, {"job_id": job_id, "selection_sha256": fingerprint})
                # A record that is some seconds old and has no launch yet reads as a worker that is gone
                # (_status): each job's record is as new as its launch.
                os.utime(job_dir / "public.json")
                failed = self._start(config)
            except BaseException:
                if second is not None:
                    pair.discard(second["clone"])  # no draft job will be made for it
                raise
            if second is not None:
                if (failed is not None or (job_dir / "cancel.json").exists()
                        or _read(job_dir / "public.json")["status"] in ENDED):
                    # A main job that could not be started, or was stopped while it was launched (a cancel
                    # then found no draft job to pass on to), has no draft job.
                    pair.discard(clone)
                else:
                    # Made only now, for the same reason: the main job's launch can take long (a scheduler's
                    # backend), and a draft job's record written before it would read as a dead worker's.
                    try:
                        self._start(self._draft(second, draft_id, config, mode))  # one that cannot start: see _start
                    except Exception as error:  # whatever it was: the main job runs, and says so
                        shutil.rmtree(self.state_root / "jobs" / draft_id, ignore_errors=True)
                        pair.discard(clone)
                        self._note(job_dir, "The draft job of this pair could not be made (" + type(error).__name__
                                   + "): this job's import finds none, and this job writes the first "
                                   "implementation itself.", "pair_not_made")
            return self.with_ways(self.status(job_id))

    def with_ways(self, record):
        """A submission's answer: the job's record ``record`` and, where the project declares performance
        claims, how the job will measure each of them (``performance_claims``: what was kept with the job when
        it was made, performance.write_ways). The receipt of the review said it for the selection the review
        opened with; this is the answer for the selection that was submitted."""
        from . import performance
        try:
            rows = performance.submitted_ways(self.state_root / "jobs" / record["job_id"])
        except (KeyError, TypeError):
            rows = None
        return {**record, "performance_claims": list(rows.values())} if rows else record

    def _second(self, planned, unselected=()):
        """Whether the selection ``planned`` runs as two jobs (nanolize.pair): what the draft job is
        made from (the second clone, the configuration it runs under and its readiness audit:
        everything that can fail is done here, before any job exists), or None for one job.

        Two jobs are made for an owner who said on, and for no other: an owner who said off or
        nothing gets one job, whatever the size of the selection and wherever its checks run.
        (Before, an owner who said nothing got two for a selection of 20,000 original tokens or
        more where a compute node could be used.) They need a controller job and a second clone
        that is the original (the same commit, inventory and sizes: files of the checkout that Git
        does not hold are not in a clone); an owner is refused where that fails (ValueError), with
        the reason.

        Where the main job's checks run makes the pair one of two kinds. A compute node they can
        use (check_executor.detect: a scheduler, a partition that is up, the state and the
        repository on storage a node sees, an owner who did not keep the checks here): a pair as
        it always was. No scheduler installed on this machine (pair.local_possible): the two jobs
        are made here all the same, a local pair, whose records say so (the result's ``here``:
        pair.PLACE and pair.PROCESSES, found by trying now). There is no floor of cores or memory
        and no condition on what a session can see: the owner asked for two jobs. A scheduler that
        is installed and cannot be used stays a refusal, and so does an owner who named it
        (detect raises). (Before, every machine without a usable node refused.)"""
        from . import check_executor, pair
        if self._config.get(pair.SETTING) != "on" or self._config.get("strategy", {}).get("name") != "controller":
            return None
        # A job whose installation checks or preparation recipes declare GPUs, on a machine without one, asks
        # its owner whether to run without them before it prepares anything (they run here wherever the job's
        # checks run). That answer chooses what the baseline and the tests are made in, so it must not be given
        # while a draft job's authors write: such a selection is one job, which asks before any author does.
        here = [kind for kind, place in check_executor.UNRUNNABLE_KINDS if place == "here"]
        if (any(check.get("gpus") for kind in here for check in check_executor.declared_checks(self._config, kind))
                and not check_executor.gpu_here()):
            raise ValueError("pair on cannot be had here: its installation checks or preparation recipes need a "
                             "GPU, which this machine has not, and the job asks its owner about them before "
                             "anything is prepared. That question is answered before any author writes, so the "
                             "run is one job (leave pair out)")
        found = check_executor.detect(check_executor.normalize(self._config["check_executor"]),
                                      [self.state_root, self.root])
        here = {}
        if found["kind"] != "slurm":
            if not pair.local_possible():
                raise ValueError("pair on needs a compute node: no compute node can be used for the main job's checks ("
                                 + public_reason(str(found.get("reason"))) + "). Two jobs share one machine only "
                                 "where none of the scheduler's commands is on this server's PATH")
            # A local pair. Its main job's own checks run on this machine too, so what a job asks its owner
            # about before it prepares anything covers every kind of check: one that declares GPUs, on a
            # machine without one, would pause the main job for a decision it may not take (a resume with
            # exclude_unrunnable is refused for a main job). Only the checks the job would run count: one of
            # a capability the selection leaves out (``unselected``) never runs, and refused a pair it had
            # nothing to do with.
            selected = {**self._config, check_executor.UNSELECTED: list(unselected)}
            needing = sum(bool(check.get("gpus")) for kind, _ in check_executor.UNRUNNABLE_KINDS
                          for check in check_executor.declared_checks(selected, kind))
            if needing and not check_executor.gpu_here():
                raise ValueError("pair on cannot be had here: " + str(needing) + (" check" if needing == 1 else " checks")
                                 + " of the selected capabilities (or of the owner's own) declare GPUs, which this "
                                 "machine has not, and without a scheduler the main job's checks run on this "
                                 "machine, where a main job may not be asked to leave them out. Settle them before "
                                 "the Submit: leave those capabilities out of the selection where it can (one that a "
                                 "required capability or a pin needs stays selected), or take the checks out of the "
                                 "manifest as the policy for what cannot be verified here says (untested), and "
                                 "submit again")
            from . import codex_boundary
            commands = codex_boundary.runner_commands(self._config)
            here = {pair.PLACE: pair.HERE,
                    pair.PROCESSES: pair.processes(commands, _worker_environment(scheduler=False))}
            warned = pair.machine_warnings()
            if here[pair.PROCESSES] == pair.ISOLATED and any(argv and Path(str(argv[0])).name == "codex" for argv in commands):
                warned = [*warned, pair.UNCONFIRMED]  # no whole Codex session has run in the wrapper anywhere yet
            if warned:
                here[pair.WARNINGS] = warned
        try:
            clone = pair.clone(self.root, self._config["base_commit"], self.state_root)
        except (OSError, RuntimeError) as error:
            raise ValueError("pair on needs a second clone of the repository: " + str(error)) from error
        from .code_size import carried_files, measure_code_size
        try:
            same = _identity(clone) == self._config["original"] and (
                self._config.get("size_measurement") is None
                or measure_code_size(clone, carried=carried_files(self._config["size_measurement"]))
                == self._config["size_measurement"])
        except BaseException:
            pair.discard(clone)
            raise
        if not same:
            pair.discard(clone)
            raise ValueError("pair on needs a second clone that is the original: a clone of the repository is not "
                             "the reviewed original (it holds files that are not committed, or parts Git keeps "
                             "elsewhere)")
        try:
            from .execution_readiness import audit_execution_readiness
            from .leaf_test_validity import exempted
            common = (clone / _text_git(clone, "rev-parse", "--git-common-dir")).resolve()
            owner = pair.draft_config(self._config, clone, common / "nanolize-execution.lock")
            readiness = audit_execution_readiness(clone, planned, require_behavior_checks=True,
                                                  exempted=exempted(None), policy=None)
        except BaseException:
            pair.discard(clone)
            raise
        return {"clone": clone, "owner": owner, "readiness": readiness, "here": here}

    def _draft(self, second, job_id, main, mode):
        """Create the draft job ``job_id`` of the pair whose main job has the configuration ``main``,
        from what _second prepared: its directory, public record and configuration
        (pair.draft_config, with the owner's profile: the review that owns the main job controls
        its draft job too, and from_saved holds what it runs under to what follows from the main
        job's). Returns the configuration; the caller starts the job."""
        from . import check_executor, pair
        from .job_tools import parallel_mode
        owner, here = second["owner"], second["here"]
        more, codes = local_pair_said(here) if here else ("", [])
        job_dir = self.state_root / "jobs" / job_id
        argv = _replace(owner["runner_argv"], rewrite.runner_paths(job_dir / "authoring"))
        branch = job_branch(argv, job_id)
        job_dir.mkdir(mode=0o700, parents=True)
        # What follows the first implementation: nothing, or in the owner's parallel mode the draft job's own
        # comparison and repairs until the main job has sealed (strategies.advice.planned).
        after = ("and stops. It designs no test, compares nothing and delivers nothing."
                 if parallel_mode(owner) is None else
                 "then compares it with the original's own checks and repairs what fails, at the latest until its "
                 "main job has sealed. It designs no test and delivers nothing, and what it compares is no evidence.")
        _save(job_dir / "public.json", {
            "job_id": job_id, "status": "queued", "phase": "queued", "branch": branch,
            "status_url": "/api/jobs/" + job_id,
            "events": [{"phase": "queued", "time": _now(), "codes": ["pair_started", *codes],
                        "message": "The draft job of a pair: it writes the first implementation on a second clone "
                                   "while its main job (" + main["job_id"] + ") freezes the contract, " + after
                                   + (" " + more if more else "")}],
            "attempt": 0, "max_attempts": owner["max_attempts"], "repair_policy": _repair_mode(owner),
            "cleanup_pending": False, "operation_contract_digest": self.operation_contract_digest, "mode": mode,
            "pair": {"role": "draft", "partner_job_id": main["job_id"], **here}})
        config = {**owner, "job_id": job_id, "branch": branch,
                  "selection": dict(main["selection"]),
                  "job_dir": str(job_dir), "execution_authorized": True, "owner_profile": self._profile,
                  "created_epoch": time.time(), "runtime": runtime.identity(),
                  # Checks that cannot be executed on this machine (they declare GPUs it has not) are left out
                  # of a draft job's one baseline, which is no evidence of anything: a draft job never stops
                  # to ask its owner about them (the main job's own run on a node). So are they in the draft
                  # job of a local pair, whatever this machine has: its main job's checks run here too, and a
                  # machine's device is theirs until the seal (check_executor.excluded reads this key alone).
                  **({} if check_executor.gpu_here() and not here else {"exclude_unrunnable_checks": True}),
                  **({"scratch": main[pair.KEY]["partner_scratch"]} if "partner_scratch" in main[pair.KEY] else {}),
                  **({check_executor.UNSELECTED: main[check_executor.UNSELECTED]} if main.get(check_executor.UNSELECTED) else {}),
                  pair.KEY: {"role": "draft", "partner_job_id": main["job_id"], "partner_job_dir": main["job_dir"],
                             "partner_root": main["root"],
                             **({"partner_scratch": main["scratch"]} if "scratch" in main else {}), **here}}
        _save(job_dir / "config.json", config)
        _save(job_dir / "execution-readiness.json", second["readiness"])
        return config

    def _start(self, config):
        """Launch a worker; a failed launch leaves a reconcilable failed record, never a hang."""
        directory = Path(config["job_dir"])
        previous = config.get("launch_generation")
        try:
            self._launch(config)
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as error:
            _save(directory / "failure.json", {"type": type(error).__name__, "message": str(error)})
            generation = config.get("launch_generation")
            launch = directory / "launches" / str(generation)
            # A scheduler may have accepted a submission whose acknowledgement was
            # lost. Its intent lease stays so cleanup can reconcile it by name. Only
            # this attempt's own submission can be uncertain: a launch that failed
            # before submitting keeps the previous generation, whose lease is old.
            uncertain = (bool(generation) and generation != previous and (launch / "lease.json").is_file()
                         and not (launch / "not-submitted.json").is_file())
            _event(directory, "failed",
                   "The execution worker could not be started."
                   + (" Scheduler submission is uncertain; run cleanup to reconcile it." if uncertain else ""),
                   status="failed", error="Worker startup failed.", cleanup_pending=uncertain,
                   resume_available=_has_checkpoint(directory) and _budget_remaining(directory, config) > 0)
            return error
        return None

    def _launch(self, config):
        _require_unified_config(config)
        directory = Path(config["job_dir"])
        probe = self._backend.probe()
        if not probe["available"] or not probe["supported"]:
            raise RuntimeError("Execution backend is unavailable or does not support the configured task")
        if config["execution_backend"]["kind"] == "slurm" and not Path(__file__).resolve().parent.parent.is_relative_to(
            Path(config["execution_backend"]["shared_root"])
        ):
            raise ValueError("The nanolize worker package must be visible inside Slurm shared_root")
        # Budget = active run time. Each launch receives what earlier launches left;
        # time between a cancellation or crash and this resume is not charged.
        consumed = _consumed_seconds(directory, config)
        remaining = float(config["job_timeout"]) - consumed
        if remaining <= 0:
            raise JobBudgetExceeded("The total job time budget was exhausted")
        generation = uuid.uuid4().hex
        owner = config["job_id"] + "-" + generation
        launched = time.time()
        config.update(launch_generation=generation, launch_owner=owner, launch_epoch=launched,
                      consumed_before_launch=consumed, deadline_epoch=launched + remaining)
        _save(directory / "config.json", config)
        python = config["execution_backend"].get("python", sys.executable)
        lease_path = directory / "launches" / generation / "lease.json"
        lease_path.parent.mkdir(mode=0o700, parents=True)
        try:
            handle = self._backend.submit([python, "-m", "nanolize.execution", "--worker", str(directory / "config.json")],
                cwd=directory, env=_worker_environment(settings=config.get("check_executor")), lease_path=lease_path,
                owner=owner, timeout=remaining)
        except BaseException:
            if not lease_path.exists():
                # Both backends write their lease before or right after the
                # irreversible step, so no owned resource exists for this launch.
                _save(lease_path.parent / "not-submitted.json", {"owner": owner, "time": _now()})
            raise
        _save(directory / "backend.json", {"owner": owner, "handle": handle, "lease_path": str(lease_path)})
        if config["execution_backend"]["kind"] == "local":
            process = self._backend.processes[owner]
            self._workers[config["job_id"]] = process
            threading.Thread(target=process.wait, name="nanolize-job-reaper-" + config["job_id"], daemon=True).start()

    def _job(self, job_id):
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("Invalid job ID")
        directory = self.state_root / "jobs" / job_id
        config = _read(directory / "config.json")
        if config.get("owner_profile") != self._profile or Path(config["job_dir"]).resolve() != directory.resolve():
            raise ValueError("Job belongs to another owner")
        return directory, config

    def _resource(self, directory):
        config = _read(directory / "config.json")
        if config.get("launch_generation"):
            lease = directory / "launches" / config["launch_generation"] / "lease.json"
            if lease.exists():
                handle = _read(lease)
                if handle.get("owner") != config["launch_owner"]:
                    raise ValueError("Current execution lease belongs to another launch owner")
                return {"owner": config["launch_owner"], "handle": handle, "lease_path": str(lease)}
            marker = lease.parent / "not-submitted.json"
            if marker.is_file() and _read(marker).get("owner") == config["launch_owner"]:
                return None  # The backend refused this launch before creating any resource.
            # A newer launch may have been submitted before its acknowledgement
            # was saved. Never fall back to an older completed resource lease.
            raise RuntimeError("Current launch acknowledgement is uncertain; reconcile its owned resources before retrying")
        return None

    def cancel(self, job_id, visitor=False, *, with_main=False):
        """Cancel the job: its worker stops, and its owned compute is released (cleanup). A job the
        owner's call by hand runs (job_debug._manual) has no worker: that call ends with its current
        tool (a step by hand looks at the cancellation before the next one) and then records the
        job cancelled; until then the job is cancelling. The owner's cancel is recorded (_owner_stop);
        a public review's visitor (``visitor``: the browser that submitted the job, through the review's
        gateway) cancels without that, and can resume what it alone stopped.

        ``with_main``: the job is the draft job of a pair and the stop is its main job's, passed on
        (by whoever stopped the main job, or by the main job's worker as it ends). That is no stop
        of this job by its owner, so none is recorded on it: whoever may resume the main job
        resumes this one with it (_resume_draft). The owner's stop of a draft job by its own id
        is recorded as any job's is, and stands until the owner resumes it by that id."""
        checks_api._require_execution(self.allow_execution)
        directory, config = self._job(job_id)
        with _lock(directory / "control.lock"):
            def request(record):
                # Atomic with the worker's terminal write: a saved result is never
                # turned into a cancellation, and cancel.json exists only while active
                # (a paused job counts: it has not ended, and nothing is left to stop).
                if record["status"] in ENDED:
                    return None
                if record["phase"] == "publishing":
                    raise ValueError("Publication has already started; cancellation cannot undo a remote push")
                _save(directory / "cancel.json", {"owner_profile": self._profile, "requested_at": _now()})
                return _with_event(record, "cancel_requested",
                                   "Owner requested cancellation; the owner's call by hand on this job ends with its "
                                   "current tool." if _by_hand(directory) else
                                   "Owner requested cancellation; confirming resource shutdown.", "cancelling")
            record = _update_public(directory, request, timeout=RECORD_LOCK_TIMEOUT)
            if not visitor and not with_main:
                _owner_stop(directory, record, "cancel")
        # A cancelled main job's draft job is cancelled with it (nanolize.pair): nothing would import what it writes.
        self._partner(directory, config, "cancel")
        if record["status"] in TERMINAL:
            return self.status(job_id)
        return self.cleanup(job_id)

    def _partner(self, directory, config, action, **options):
        """Pass ``action`` (cancel or hold) of the main job at ``directory`` on to its draft job;
        nothing for any other job. The draft job is this owner's too, so the same controller acts on
        it. A draft job that could not be reached keeps running and spending, so the main job's
        record says so, with the draft job's id for the owner to act on."""
        from . import pair
        if pair.role(config) != "main":
            return
        partner = pair.partner(config)["job_id"]
        try:
            getattr(self, action)(partner, with_main=True, **options)
        except (OSError, ValueError, KeyError, RuntimeError, JobStopped) as error:
            self._note(directory, "The draft job of this pair (" + partner + ") did not take the " + action + " ("
                       + type(error).__name__ + "); " + action + " it by its id.", "draft_not_reached")

    @staticmethod
    def _note(directory, message, code):
        """One more event on a job's record, which stays in the status and phase it has."""
        _update_public(directory, lambda record: _with_event(
            dict(record), record.get("phase") or "queued", message, record["status"], event_codes=[code]),
            timeout=RECORD_LOCK_TIMEOUT)

    def _draft_under_way(self, config):
        """For a main job whose import is still to come: (its draft job's id, that job's status)
        where the draft job has not stopped and runs on other nanolize code than this, else None.
        Read-only: asked before an adopting resume touches either job of the pair."""
        from . import pair
        if pair.role(config) != "main" or _progress(config).get(pair.IMPORT) is not None:
            return None
        other = pair.partner(config)
        try:
            if not (other["job_dir"] / "config.json").is_file():
                return None
            status = self._status(other["job_id"])["status"]
            if status in TERMINAL or not _other_runtime(_read(other["job_dir"] / "config.json")):
                return None
        except (OSError, ValueError, KeyError):
            return None
        return other["job_id"], status

    def _resume_draft(self, config, visitor, adopt_runtime=False):
        """What a resume of a main job does for its draft job while the main job's import is still
        to come, once nothing refuses the main job's own resume any more (or the main job was found
        running and only its pending hold was taken back): the draft job goes on with it.

        A draft job that stopped (with the main job, or by itself with a resume offered) is
        resumed; one that is under way has a hold its worker did not take yet withdrawn, as the
        main job's is. So the main job's worker, which goes straight to its import after its seal,
        finds a draft job that is under way and not one it would give up for good.

        A draft job that is paused for its scope baseline (_waits_for_scope) is not taken along.
        That pause waits for its owner's word on what that job found, before any of its authors
        is paid, and a resume of the main job is not that word: a host that nobody attends
        resumes a main job that waits for its compute node again and again, and is told to leave
        a job paused for its scope baseline as it is. Such a draft job goes on when it is resumed
        by its own id; left paused, the main job's import gives it up. The main job's record says
        so once while that sentence stands among its events, not at every resume of that host.

        Returns a sentence for the main job's events when the draft job stays stopped: its owner
        stopped it by its own id (OWNER_STOP: that word stands until the owner resumes it by that
        id), it is paused for its scope baseline, its outcome is final, it waits for an answer,
        its runtime differs (the owner's ``adopt_runtime`` is passed on to it, so a pair is taken onto
        the resuming code together). The main job goes on all the same and writes the first implementation
        itself. A draft job that cannot be resumed now and can in a moment (its worker is still
        stopping, it is being cancelled, its owner calls its tools by hand) is not given up: the
        resume of the pair is refused (RuntimeError) with what to do."""
        from . import pair
        if pair.role(config) != "main" or _progress(config).get(pair.IMPORT) is not None:
            return None
        other = pair.partner(config)
        partner = other["job_id"]
        try:
            if not (other["job_dir"] / "config.json").is_file():
                return None  # it could not be made, which the main job's record said then
            record = self._status(partner)
            status = record["status"]
            if status in ENDED - {"failed", "cancelled"}:
                return None  # ready: nothing stops it any more
            if (other["job_dir"] / OWNER_STOP).is_file():
                return ("The draft job of this pair (" + partner + ") stays stopped, as its owner stopped it by "
                        "its own id: this job's import finds it so, and this job writes the first implementation "
                        "itself. Resume it by its id before this job's import for its work to be taken.")
            if _waits_for_scope(record):
                said = ("The draft job of this pair (" + partner + ") stays paused for its scope baseline: a "
                        "resume of this job does not resume it, and it calls no author while it waits. It goes on "
                        "with what it found when it is resumed by its own id (nanolize job-resume), before this "
                        "job's import for its work to be taken; left paused, this job's import finds it so, and "
                        "this job writes the first implementation itself.")
                # A main job that waits for its node is resumed many times, and its record keeps a hundred events.
                events = _read(Path(config["job_dir"]) / "public.json").get("events") or []
                return None if any(event.get("message") == said for event in events) else said
            if adopt_runtime and self._draft_under_way(config):
                # Not reached through resume, which asks first (_resume); kept here so that no caller
                # takes back the hold of a draft job that the word cannot take along.
                raise RuntimeError("It " + _DRAFT_UNDER_WAY % status)
            if status in ("paused", "failed", "cancelled"):
                self.resume(partner, visitor=visitor, adopt_runtime=adopt_runtime)
            elif _by_hand(other["job_dir"]):
                raise RuntimeError("Its owner is calling its tools by hand; resume the main job once they have ended")
            elif status == "cancelling" or (status not in TERMINAL and self._stopping(other["job_dir"])):
                raise RuntimeError(("It is being cancelled" if status == "cancelling" else
                                    "Its worker took the hold and is still stopping")
                                   + "; resume the main job again in a moment")
        except RuntimeError as error:
            raise RuntimeError("The draft job of this pair (" + partner + ") cannot be resumed now. "
                               + str(error)) from error
        except (OSError, ValueError, KeyError, JobStopped) as error:
            return ("The draft job of this pair (" + partner + ") was not resumed (" + type(error).__name__ + "): "
                    "this job's import finds it stopped, and this job writes the first implementation itself.")
        return None

    def answer(self, job_id, request_id, text):
        """The owner's answer to a question of the job's controller, given on the review's own page: what
        ``nanolize job-answer`` records (job_tools.manage.answer_clarification), and like it, it runs
        nothing. The job stays as it is: one that waits for the answer is resumed by its owner afterwards.
        Returns the job's public record."""
        if not isinstance(request_id, str) or not isinstance(text, str):
            raise ValueError("An answer names its question (request_id) and says the answer (answer)")
        directory, _ = self._job(job_id)
        from .job_tools.manage import answer_clarification
        answer_clarification(directory, request_id, text)
        return self.status(job_id)

    def cleanup(self, job_id):
        """Retry release of this job's owned compute lease; retain candidate evidence."""
        checks_api._require_execution(self.allow_execution)
        directory, config = self._job(job_id)
        record = _read(directory / "public.json")
        if record["status"] not in TERMINAL and not (directory / "cancel.json").exists():
            raise ValueError("Cancel the active job before releasing its resources")
        if _by_hand(directory):
            # The owner's call by hand runs the job, in the owner's process: no worker of it is left
            # to stop, and that call records the cancellation once it has ended (job_debug._settled).
            return self.status(job_id)
        resource = self._resource(directory)
        outcome = {"terminal": True, "cleanup_pending": False}
        if resource:
            outcome = self._backend.cancel(resource["handle"], owner=resource["owner"])
        pending = not outcome.get("terminal") or outcome.get("cleanup_pending", False)
        if config.get("runner_trial") is True:
            from . import runner_trial
            runner_trial.release(config)  # the temporary directory of a trial whose worker was killed
        _save(directory / "cleanup.json", {"owner_profile": self._profile, "time": _now(),
            "state": "cleanup_pending" if pending else "released", "backend": outcome,
            "retained_artifacts": ["worktree", "branch", "baseline", "private_logs", "authoring"]})
        cancellation = _read(directory / "cancel.json") if (directory / "cancel.json").exists() else None
        cancelled = cancellation is not None
        budget_expired = cancelled and cancellation.get("reason") == "budget_exhausted"
        owner_cancelled = cancelled and (not budget_expired or bool(cancellation.get("after_cancel")))
        resumable = (not budget_expired and _has_checkpoint(directory)
                     and _budget_remaining(directory, config) > 0)

        def settle(current):
            if (not cancelled or (current["status"] in TERMINAL and current.get("result"))
                    or (budget_expired and current["status"] == "paused")):
                # A saved result is final; a racing cancellation only updates resource state. So
                # is the pause of a job that ran out of budget: it waits for its owner's addition.
                if current.get("cleanup_pending", False) == pending:
                    return None
                return _with_event(current, "cleanup_pending" if pending else _phase_before_cleanup(current),
                                   "Owned compute resource shutdown is not yet confirmed; cleanup can be retried."
                                   if pending else "Owned compute resources were released.",
                                   current["status"], cleanup_pending=pending)
            if pending:
                if (current["status"], current.get("phase"), current.get("cleanup_pending")) == (
                        "cancelling", "cleanup_pending", True):
                    # Said already. A reset from another machine asks twice a second while the worker
                    # stops itself, and filled the record's hundred events with this one sentence.
                    return None
                return _with_event(current, "cleanup_pending",
                                   "Owned compute resource shutdown is not yet confirmed; cleanup can be retried.",
                                   "cancelling", cleanup_pending=True)
            if (budget_expired and not owner_cancelled and _has_checkpoint(directory) and not current.get("result")
                    and current["status"] not in TERMINAL and not _refused_for_good(directory)):
                # Out of run time with a checkpoint, and not settled yet: the job waits for its owner,
                # as its own worker says when it settles the record first (_worker). The record the
                # deadline marked (_status: cancelling, no resume offered) is such a one. A record
                # that was settled another way (a failure), one whose resume was refused for a reason
                # no budget mends, and one its owner had cancelled before the deadline stay as they are.
                return _paused(current, _budget_pause("budget_exhausted", config, directory), cleanup_pending=False,
                               waits_for="budget_exhausted")
            # Releasing resources never revives a resume the worker or a refused
            # resume already ruled out (invalid evidence, no budget, no checkpoint).
            return _with_event(current, "budget_exhausted" if budget_expired else "cancelled",
                               "Owned computation stopped; candidate and evidence were retained.",
                               "failed" if budget_expired else "cancelled", cleanup_pending=False,
                               resume_available=resumable and current.get("resume_available") is not False)

        _update_public(directory, settle, timeout=RECORD_LOCK_TIMEOUT)
        return self.status(job_id)

    @staticmethod
    def _extension(config, record, seconds=None, tokens=None, deliver=False):
        """``config`` with what an owner adds to a stopped job's budget: ``seconds`` of active run
        time, ``tokens`` on its token limit, or (``deliver``) the word that the job delivers the
        best candidate it has at the end of its budget instead of waiting for more. Nothing is
        saved: resume applies it (_extend) once it is certain to start the job.

        Running out of a budget ends a launch, not the work: the checkpoint, the candidates and the
        evidence stay. A job with its final result, or one still running, takes none."""
        if record["status"] not in TERMINAL or record.get("result"):
            raise ValueError("A budget is added to a job that stopped without a result; this job "
                             + ("has its final result" if record.get("result") else "is still running"))
        config = dict(config)
        # *_owner keeps what the owner configured: the job's owner profile is of that configuration
        # (from_saved), and what a resume adds is the job's, not a new owner's.
        if seconds is not None:
            seconds = _budget(seconds, "extra_seconds")
            config.setdefault("job_timeout_owner", config["job_timeout"])
            config["job_timeout"] = _budget(float(config["job_timeout"]) + seconds, "job_timeout")
        if tokens is not None:
            if type(tokens) is not int or not 1 <= tokens <= 10 ** 12:
                raise ValueError("extra_tokens must be an integer from 1 to 1000000000000")
            if config.get("max_total_tokens") is None:
                raise ValueError("This job has no token limit to add to")
            config.setdefault("max_total_tokens_owner", config["max_total_tokens"])
            config["max_total_tokens"] = min(10 ** 12, config["max_total_tokens"] + tokens)
        if deliver:
            config["deliver_at_budget"] = True
        return config

    @staticmethod
    def _time_stopped(directory, spent):
        """Whether a budget is what a stopped job without a resume offer lacks: it has a checkpoint,
        nothing but the spent budget refused an earlier resume, and a budget is what ended it: its
        time is spent (``spent``, before any is added), or its worker, a cancellation or a resume
        stopped for time or for the owner's token limit. What the owner adds re-offers a resume to
        such a job and to no other: not to one that reached its attempt limit, and not to one
        whose evidence no resume continues from."""
        def read(name):
            try:
                return _read(directory / name)
            except (OSError, ValueError):
                return {}
        if not _has_checkpoint(directory):
            return False
        refused = read("resume-refusal.json").get("type") if (directory / "resume-refusal.json").is_file() else None
        if refused not in (None, "JobBudgetExceeded"):
            return False
        return (spent or refused == "JobBudgetExceeded"
                or read("failure.json").get("type") in ("JobBudgetExceeded", "TokenBudgetExceeded")
                or read("cancel.json").get("reason") == "budget_exhausted")

    @staticmethod
    def _extend(directory, config, added=True, at_trial=False):
        """Save a configuration with what a resume gave the job (_extension: more budget, ``added``,
        or the owner's word to deliver what there is), and take back what only the spent budget had
        recorded. Called when the resume can no longer be refused. ``at_trial``: the job waits for
        its runners' trial and has no checkpoint to continue from."""
        _save(directory / "config.json", config)
        cancel, refusal = directory / "cancel.json", directory / "resume-refusal.json"
        if cancel.is_file() and _read(cancel).get("reason") == "budget_exhausted":
            cancel.unlink()
        if refusal.is_file() and _read(refusal).get("type") == "JobBudgetExceeded":
            refusal.unlink()

        def extend(current):
            if current["status"] not in TERMINAL or current.get("result"):
                return None
            return _with_event(current, "budget_extended",
                               "The owner added to the job's budget; it continues at its first step." if at_trial
                               else "The owner added to the job's budget; it continues from its checkpoint." if added
                               else "The owner asked for the best candidate there is; it is delivered with what "
                                    "it still fails listed.",
                               current["status"], resume_available=True)

        _update_public(directory, extend)

    def resume(self, job_id, extra_seconds=None, extra_tokens=None, deliver=False, checks_local=False,
               exclude_unrunnable=False, visitor=False, adopt_runtime=False):
        """Resume a stopped job from its checkpoint. A job that ran out of time or of its owner's
        tokens with nothing accepted to deliver waits for this: ``extra_seconds`` adds that much
        active run time to its budget, ``extra_tokens`` that many tokens to its limit, and
        ``deliver`` lets it deliver the best candidate it has instead. What is added is saved only
        when the resume starts the job: a resume that is refused, whatever for, leaves the budget
        as it was, and a budget re-offers a resume only where a budget was what stopped the job.

        A job whose compute node could not be used waits too. Its owner resumes it once the
        scheduler runs batches again, or with ``checks_local`` moves its checks to this machine
        (check_executor.move_local): the job then captures the original's baseline again here
        before it compares anything. A job whose contract is sealed never makes that move itself
        (before the seal nothing can wait, and a job under auto does: check_executor.fall_back).

        A job whose freeze found checks it cannot execute here (they need a GPU) waits before it
        created anything. ``exclude_unrunnable`` runs it without them: none of them runs, and each
        is reported as EXCLUDED_REPORTED says for its kind. A plain resume looks again where the
        checks can run.

        The owner's stop wins: a job its owner held or cancelled (_owner_stop) is not resumed by a
        public review's visitor (``visitor``, see cancel): OwnerStopped. The owner's resume takes the
        stop back, also when it is refused for another reason. The stop stands where a resume that
        would take the job onto this code (``adopt_runtime``, below) is refused before anything is
        touched: for a job that has not stopped, for a draft job under way, and for a job whose plan
        states a rule of the cut this code does not have (_other_cut).

        A job runs on the nanolize code that created it, and a resume by other code is refused
        (RuntimeMismatch, not final: that version can still resume it). ``adopt_runtime`` is the
        owner's word to take the job onto the code that resumes it: allowed where the job's
        operation contract is this code's (_adoption_refused), saved with the job when the resume
        starts it (_adopt_runtime: its configuration names this code and keeps the earlier one, its
        record gets the event runtime_adopted before the launch, and runtime_adopted_not_started
        after it where no worker could be started), and never a visitor's. It changes nothing for
        a job of this code, and the draft job of a pair is taken along. Only a job that has stopped
        is taken: where its worker still runs it, or the draft job of the pair it is the main job
        of is under way on its own code, the resume is refused before anything is touched (the
        owner's holds stand), and the way is to hold the job and to resume it once it, and its
        draft job, are paused.

        A job is judged by its record, and a record that says the job has not stopped can be one its
        worker was about to settle: where no worker runs such a job any more, the record is read
        again and the job is judged once more by it (_resume)."""
        checks_api._require_execution(self.allow_execution)
        return self._resume(job_id, extra_seconds, extra_tokens, deliver, checks_local, exclude_unrunnable, visitor,
                            adopt_runtime=adopt_runtime)

    def _resume(self, job_id, extra_seconds, extra_tokens, deliver, checks_local, exclude_unrunnable, visitor,
                first=True, adopt_runtime=False):
        """resume's rules, under the job's control.lock. ``first``: this is the call's first judgement
        of the job. The second, which the first makes where it read a record its worker had not
        settled yet, runs inside the first one's lock, reads everything again and makes no third."""
        directory, config = self._job(job_id)
        with (_lock(directory / "control.lock") if first else contextlib.nullcontext()):
            if _by_hand(directory):
                raise RuntimeError("The owner is calling job tools by hand on this job; resume it once they have ended")
            if visitor and adopt_runtime:
                raise RuntimeMismatch("Only the owner of a job takes it onto other nanolize code (adopt_runtime); "
                                      "a visitor of a public review does not")
            record = self._status(job_id)
            if record["status"] in {"succeeded", "completed_with_gaps", "draft_ready"}:
                # Idempotent re-delivery: a completed job never runs again. Nor does a draft job whose first
                # implementation is saved (nanolize.pair): that is all a draft job does.
                return self.status(job_id)
            saved, current = _job_runtime(config), runtime.identity()
            if (adopt_runtime and record["status"] not in TERMINAL and saved not in (None, current)
                    and self._worker_runs(directory)):
                # A job is taken onto other code once it has stopped. Refused here, before anything is
                # touched: a resume of a job that runs takes back a hold its worker has not taken yet
                # (below), which is right for the code the job runs on and would leave this owner with a
                # job that runs on, on its old code, unheld and with nothing said. The owner's stop and
                # the hold stand, and the draft job of a pair is not resumed. A record that says the job
                # has not stopped although no worker runs it is judged once more below, with the word.
                codes = ("its worker runs it on nanolize " + str(saved["version"]) + " (" + str(saved["digest"])[:12]
                         + "), and this session runs " + current["version"] + " (" + current["digest"][:12] + "). ")
                if record["status"] == "cancelling":  # it will not pause: it ends cancelled
                    raise RuntimeError(
                        "This job is being cancelled and has not stopped: " + codes + "A job is taken onto other "
                        "code once it has stopped: this one ends cancelled, and a cancelled job with a checkpoint "
                        "is resumed with adopt_runtime as any other. Nothing was changed")
                raise RuntimeError(
                    "This job has not stopped: " + codes + "A job is taken onto other code once it has stopped: "
                    "hold it (nanolize job-hold) and resume it with adopt_runtime when its status is paused. "
                    "Nothing was changed, and a hold that waits for its worker stands")
            under_way = self._draft_under_way(config) if adopt_runtime and saved not in (None, current) else None
            if under_way:
                # A pair is taken onto other code together. Refused before either job is touched: the
                # resume of a main job takes back a hold its draft job's worker has not taken yet
                # (_resume_draft), and the pair then ran on two codes, unheld, with nothing on record.
                raise RuntimeError("The draft job of this pair (" + under_way[0] + ") " + _DRAFT_UNDER_WAY % under_way[1])
            if visitor and (directory / OWNER_STOP).is_file():
                raise OwnerStopped("The owner stopped this job; only the owner can resume it")
            # Asked before anything of the job is touched, and said where the adoption is judged (below): a
            # resume that would take a job of other code onto this code, which cannot cut the job's plan
            # (_other_cut), leaves the owner's stop standing too. Before, the stop was lifted on the next
            # line and the refusal came after it: the job's configuration and record were what they had
            # been, as the refusal's words say, and its hold was gone, so that a visitor's later resume on
            # the plan's own version was no longer kept from it. Every refusal comes where it came, and
            # a resume of any other job lifts the stop where it did.
            other_cut = _other_cut(directory, resumed=True) if adopt_runtime and _other_runtime(config) else None
            if not other_cut:
                (directory / OWNER_STOP).unlink(missing_ok=True)  # the owner's resume (a visitor's finds none)
            waits = record.get("waits_for") if record["status"] == "paused" else None
            unrunnable = waits == "checks_unrunnable"
            # A job that waits before it created anything continues from the start, and one whose original
            # changed under its first baseline capture continues its freeze there: neither has a checkpoint
            # to validate. Nor has a controller job its owner held in its freeze (job_runner._held), which
            # goes on after the freeze steps that ran. A job is paused without a checkpoint only by one of
            # these waits or by that hold; no tool runs by
            # hand on one that waits before anything was created (job_debug._manual), and calls by hand
            # and authorizations leave a paused job's wait as it was (job_debug._still_waiting).
            fresh = record["status"] == "paused" and not _has_checkpoint(directory)
            if exclude_unrunnable and not unrunnable:
                raise ValueError("This job does not wait for a decision on checks that cannot be executed here")
            if exclude_unrunnable:
                from . import pair
                if pair.role(config) == "main":
                    # The decision leaves checks and preparation recipes out, so it chooses what the baseline
                    # and the tests are made in, and the draft job's authors may have written already.
                    raise ValueError("The main job of a pair takes no decision on its checks: its draft job's "
                                     "authors write meanwhile, and nothing chosen with their work in view may "
                                     "reach the tests or the baseline. Cancel the pair and start the run again as "
                                     "one job (pair off), which asks before any author writes")
            if deliver:
                if waits not in ("budget_exhausted", "token_budget_exhausted"):
                    raise ValueError("deliver is for a job that waits for more run time or tokens; this job does not")
                if not _verified_candidate(config):
                    raise ValueError("No candidate of this job was verified yet: there is none to deliver. Add to "
                                     "its budget instead")
            if checks_local:
                from . import check_executor, pair
                from .job_tools import layout
                if pair.here(config):
                    # A local pair: both jobs' checks run on this machine from the start.
                    raise ValueError("The checks of this job run on this machine already (a local pair): there is "
                                     "nothing to move. Resume it without checks_local")
                if pair.role(config) == "main":
                    # Its draft job's authors work on this machine: which of the job's tests pass their gates
                    # must not depend on that load (pair.executor).
                    raise ValueError("The main job of a pair keeps its checks on a compute node: resume it once "
                                     "the scheduler runs batches again")
                if layout(config) == "shared":
                    # Its baseline is sealed with its contract (freeze.original_baseline): no later
                    # step captures one, so every comparison here would only say the place changed.
                    raise ValueError("A fixed job's baseline is sealed with its contract and is not captured again: "
                                     "resume it once the compute node can be used, or start a new run with "
                                     "check_executor local")
                check_executor.movable(config)
                if record["status"] not in TERMINAL:
                    # Moved where a resume starts the job: one that a worker runs, is about to run or
                    # is being cancelled would be answered with its status and nothing moved.
                    raise ValueError("A job's checks are moved to this machine once it has stopped; this job is "
                                     + record["status"] + ". Resume it with checks_local once it has stopped "
                                     "(nanolize job-hold stops a running job after its current step)")
            extended = extra_seconds is not None or extra_tokens is not None or bool(deliver)
            spent = _budget_remaining(directory, config) <= 0  # before any time is added
            record_config = config  # as the job was left: what its pause said is said of this
            if extended:  # in memory until the job starts
                config = self._extension(config, record, extra_seconds, extra_tokens, deliver)
            # A resume without what the job waits for starts nothing; it is told what works for it
            # (the same words as its pause). The best candidate there is needs time for its delivery too.
            if waits == "budget_exhausted" and extra_seconds is None and (spent or not deliver):
                raise JobBudgetExceeded(_budget_pause(waits, record_config, directory) + (
                    " A delivery of the best candidate needs run time as well." if deliver else ""))
            if waits == "token_budget_exhausted" and ((extra_tokens is None and not deliver)
                                                      or (spent and extra_seconds is None)):
                raise TokenBudgetExceeded(_budget_pause(waits, record_config, directory))
            if (record["status"] in TERMINAL and record.get("resume_available") is not True
                    and not (extended and self._time_stopped(directory, spent))):
                # The outcome is final (an attempt or time limit, invalid evidence, a
                # refused earlier resume): only the record's own offer allows a resume.
                if record.get("interrupted") == "freeze":
                    # Said first, and whatever is left of its budget: more run time continues nothing either.
                    raise FreezeInterrupted(FREEZE_INTERRUPTED)
                if _budget_remaining(directory, config) <= 0:
                    raise JobBudgetExceeded("The total job time budget was exhausted")
                raise ResumeUnavailable("This job's outcome is final and it cannot be resumed; start a new run")
            other = _other_runtime(config)
            if other:
                # Not final: that version can still resume it. The owner's word takes the job onto this
                # code instead, where both run by one operation contract; it is saved only where the
                # resume starts the job, as a budget is (see below).
                refused = _adoption_refused(config) if adopt_runtime else other
                if adopt_runtime and not refused:
                    # Both codes run by one operation contract, and the job's plan may still be cut by a rule
                    # this code does not have (a later version's): this code cannot cut that plan, and does
                    # not take the job. Said here, where the adoption is judged, and asked above, before
                    # anything of the job is touched, so that the version that made the plan can still
                    # resume it and the owner's stop stands. Before, the adopting resume was accepted, the
                    # job's configuration named this code, and the worker's refusal (_require_known_cut)
                    # then ended the job for every version, with words that told its owner to go on with
                    # the other one. (The status still offers the adoption: it is read every few seconds,
                    # and a plan is too large to be read that often.)
                    refused = other_cut
                if refused:
                    raise RuntimeMismatch(refused)
            adopting = bool(other)
            try:
                _require_unified_config(config)
            except CheckpointInvalid as error:
                _refuse_resume(directory, error)
                raise
            resource = self._resource(directory)
            if resource:
                observed = self._backend.poll(resource["handle"], owner=resource["owner"])
                # A worker that settled its record, or took the owner's hold, is on its way out: a
                # resume waits for it rather than answering with the status it is leaving.
                stopping = not observed["terminal"] and (record["status"] in TERMINAL or self._stopping(directory))
                if stopping:
                    observed = self._await_exit(resource)
                if observed.get("worker_stopped") and not observed["terminal"]:
                    observed = self._backend.cancel(resource["handle"], owner=resource["owner"])
                if not observed["terminal"]:
                    if stopping:
                        raise RuntimeError("The job's worker is still stopping; resume it again in a moment")
                    # The job runs on, with a hold its worker had not taken withdrawn: so does the draft
                    # job of a pair, which was asked to hold with it (nanolize.pair).
                    if record["status"] != "cancelling":  # one that is being cancelled does not go on
                        unresumed = self._resume_draft(config, visitor, adopt_runtime)
                        if unresumed:
                            self._note(directory, unresumed, "draft_not_resumed")
                    return self.status(job_id)  # Idempotent replay never starts a duplicate local or scheduler job.
            if record["status"] not in TERMINAL:
                # The record said that the job had not stopped, and no worker runs it any more: its worker
                # settled the record after that read. A worker that takes a hold writes the paused record a
                # moment later (the wait above is for that worker), and a job can pause or end by itself
                # between the read and the look at its worker. The job is what its record says now, so it
                # is judged once more, from the top and by that record: a job that ended is answered as
                # one that ended, a job that waits for a budget is told what it lacks and keeps waiting, a
                # job paused in its freeze has no checkpoint to validate. Going on with the first read
                # started a job that had ended, and failed a job that only waited: with a refusal for a
                # checkpoint that a job in its freeze never had, or for run time that the job waited for.
                if first:
                    return self._resume(job_id, extra_seconds, extra_tokens, deliver, checks_local, exclude_unrunnable,
                                        visitor, first=False, adopt_runtime=adopt_runtime)
                # Read twice and not settled yet: nothing is recorded, and the next resume reads again.
                raise RuntimeError("The job's record still says " + record["status"] + " although no worker "
                                   "runs it; resume it again in a moment")
            # Only active run time is charged, so a long cancellation does not block a resume.
            if _budget_remaining(directory, config) <= 0:
                error = JobBudgetExceeded("The total job time budget was exhausted; add run time to continue "
                                          "(extra_seconds, or nanolize job-resume --add-seconds N)")
                if record["status"] != "paused":  # a job that waits for more budget keeps waiting
                    _refuse_resume(directory, error)
                raise error
            # A checkpoint this runtime can never continue stops the resume offer. The
            # worker then recovers and validates it fully before any other step.
            if not fresh:  # a wait before the first checkpoint has nothing to validate
                from .job_tools.contract import reconcile
                reconcile(directory)  # an unsealed change of contract is undone first
                try:
                    _recoverable_checkpoint(config)
                except CheckpointInvalid as error:
                    _refuse_resume(directory, error)
                    raise
            from .job_tools.manage import waiting
            if waiting(directory):  # not final: the owner answers, then resumes
                raise AwaitingAnswer("The job waits for the owner to answer " + ", ".join(waiting(directory))
                                     + "; answer it first (nanolize job-answer), then resume")
            requested = _pause(directory)["awaiting"]  # a revision request: the owner authorizes, then resumes
            if requested:
                raise AwaitingAnswer("The job waits for the owner to authorize " + ", ".join(requested)
                                     + "; authorize it first (nanolize job-authorize), then resume")
            _original(config)
            # A job that waits for its runners' trial did nothing yet: it has no checkpoint, and says so.
            at_trial = waits == "runner_trial_failed" and fresh
            # The draft job of a pair goes on with its main job (nanolize.pair): only here, where nothing
            # refuses the main job's resume any more, and before its worker starts, which goes to its import.
            unresumed = self._resume_draft(config, visitor, adopt_runtime)
            if extended:
                self._extend(directory, config, added=extra_seconds is not None or extra_tokens is not None,
                             at_trial=at_trial)  # nothing refuses the resume any more
            if checks_local:
                check_executor.move_local(config)
            if exclude_unrunnable:  # the owner's decision, saved with the job: every later launch runs without them
                config = {**config, "exclude_unrunnable_checks": True}
                _save(directory / "config.json", config)
            if adopting:
                # The owner's word, saved with the job before its worker is started: a worker that does
                # start, also one whose submission stays uncertain, is never one of a code the job does
                # not name. The record says it before the launch too (below).
                config = _adopt_runtime(config)
                _save(directory / "config.json", config)
            (directory / "cancel.json").unlink(missing_ok=True)
            from .job_runner import release
            release(directory)
            _event(directory, "queued",
                   "Resuming the job at its first step: the trial of its runners is made again before anything "
                   "is prepared." if at_trial
                   # A job that waits in its freeze (its owner's hold, an original that changed under its
                   # baseline, an agent that did not answer) has no checkpoint that could have been validated.
                   else "Resuming the job in its freeze: it has no checkpoint yet, and goes on after the freeze "
                        "steps that ended." if fresh
                   else "Validated checkpoint accepted; resuming only unfinished stages.",
                   status="queued", reopen=True, cleanup_pending=False)
            if checks_local:
                _event(directory, "queued", "The owner moved the job's checks to this machine; the original's "
                       "baseline is captured again here before anything is compared.", status="queued")
            if unresumed:
                _event(directory, "queued", unresumed, status="queued", event_codes=["draft_not_resumed"])
            if adopting:  # before the launch: a resume that dies in it leaves no job on a code its record does not name
                _event(directory, "queued", _adoption_said(config), status="queued", event_codes=["runtime_adopted"])
            error = self._start(config)
            if adopting and error is not None:  # in the status the failed launch left
                self._note(directory, _adoption_not_started(config), "runtime_adopted_not_started")
            if error is not None:
                raise error
        return self.status(job_id)

    def _worker_runs(self, directory):
        """Whether a worker of the job's current launch is found running. Asked before a resume
        touches anything: nothing is waited for, stopped or withdrawn here. A worker that has ended
        and left processes of its own behind is not one that runs the job."""
        resource = self._resource(directory)
        if not resource:
            return False
        observed = self._backend.poll(resource["handle"], owner=resource["owner"])
        return not (observed["terminal"] or observed.get("worker_stopped"))

    @staticmethod
    def _stopping(directory):
        """Whether a running controller job's worker took the owner's hold and is stopping. A hold
        no worker took yet is withdrawn instead (the resume is the owner's newer word): the job
        runs on. A fixed job's hold stays until its worker stops (see job_runner)."""
        from .job_runner import HELD, hold_path
        path = hold_path(directory)
        if path.parent == directory:
            return False
        try:
            path.unlink()
            return False
        except FileNotFoundError:
            return path.with_name(HELD).is_file()

    def _await_exit(self, resource):
        """Poll a worker that is on its way out until it exits (bounded; see resume)."""
        deadline = time.monotonic() + WORKER_EXIT_WAIT
        while True:
            observed = self._backend.poll(resource["handle"], owner=resource["owner"])
            if observed["terminal"] or observed.get("worker_stopped") or time.monotonic() >= deadline:
                return observed
            time.sleep(0.05)

    def _check_names(self, names, config, directory=None):
        """``names`` as the sorted names of checks this job runs (the manifest's behavior checks and
        the owner's delivery checks; for a job that exists, also those of its own plan, which a
        change of contract may have added to); ValueError for anything else. Read from the job's
        configuration, not from this controller's plan: a controller loaded for an existing job
        (from_saved, as job-unstable does) has none."""
        known = {check["name"] for check in config["manifest"]["checks"]} | {
            check["name"] for check in config.get("candidate_checks") or []}
        if directory is not None and (directory / "plan.json").is_file():
            known |= {check["name"] for check in _read(directory / "plan.json").get("manifest", {}).get("checks", [])
                      if isinstance(check.get("name"), str)}
        if (not isinstance(names, (list, tuple)) or not all(isinstance(name, str) for name in names)
                or set(names) - known):
            raise ValueError("known_unstable_checks names checks of this job: "
                             + ", ".join(sorted(str(name)[:80] for name in set(map(str, names)) - known)[:5]))
        return sorted(set(names))

    def mark_unstable(self, job_id, names):
        """The owner declares checks of a job unstable while it runs or waits: a check that both
        failed and passed on the same code then no longer blocks acceptance (it is listed instead;
        see job_tools.acceptance.known_unstable). Nothing runs; the next evaluate_acceptance reads it."""
        directory, config = self._job(job_id)
        from .job_tools.acceptance import KNOWN_UNSTABLE, known_unstable
        with _lock(directory / "control.lock"):
            checks = sorted(known_unstable(config) | set(self._check_names(names, config, directory)))
            _save(directory / KNOWN_UNSTABLE, {"schema_version": 1, "checks": checks, "time": _now()})
        return {"job_id": job_id, "known_unstable_checks": checks}

    def hold(self, job_id, *, with_main=False):
        """Stop the job after its current step, resumable (a controller job is then paused), also
        in its freeze: a controller job holds between two freeze steps and a resume goes on after
        the steps that ran. A fixed job's freeze is one step, so before its first checkpoint it
        holds once it has one. That is when its contract is sealed, after the whole freeze, which
        can be hours: the event says so, and the answer says which of the two applies (``hold``,
        see status). Only the owner holds a job, and that is recorded (_owner_stop); not on a draft
        job that holds because its main job does (``with_main``, see cancel)."""
        directory, config = self._job(job_id)
        with _lock(directory / "control.lock"):
            record = self._status(job_id)
            from .job_runner import hold, holding
            if record["status"] not in TERMINAL and not holding(directory):
                hold(directory)
                _event(directory, record.get("phase") or "queued",
                       "The owner asked the job to hold after its current step." if _has_checkpoint(directory)
                       else "The owner asked the job to hold after its current step. It is in its freeze, where "
                            "a step can take long (a baseline, the test design): the job holds "
                            "when the one it is in has ended, and a resume goes on after the steps that ended."
                       if _holds_at(directory, config) == "current_step"
                       else "The owner asked the job to hold. It has no checkpoint yet: the freeze (runner trial, "
                            "baseline, test design) runs to its end first, and the job holds once its "
                            "contract is sealed. To stop it before that, cancel it; nothing of a freeze is resumable.",
                       status=record["status"], event_codes=[OWNER_HOLD_REQUESTED])
            if not with_main:
                _owner_stop(directory, record, "hold")
        self._partner(directory, config, "hold")  # the two jobs of a pair hold together
        return self.status(job_id)

    def status(self, job_id):
        """The public record; Resume is offered only where this runtime could perform it (not saved).
        A job of other nanolize code is offered none; where its operation contract is this code's, the
        record says that its owner's adopting resume continues it here (``adopt_runtime_available``,
        see resume), which is no action of a page. Such a job says what it is to this session in a
        field of its own, whether it runs or has stopped (``other_code``, see other_code): which code
        it runs on, since when and by whose word, and that this session reads it and resumes none of it.

        ``actions`` lists the controls the pages offer; each request is checked again when sent.
        A paused job also says why it waits (``pause``, see _pause): it can be cancelled, and
        resumed once nothing it waits for is left. A job that still runs although its owner asked
        it to hold says when the hold takes effect (``hold``): after its current step, or, for a
        fixed job that has no checkpoint yet, only once its contract is sealed (_holds_at). A job that waits
        for more run time or tokens resumes only with them, or with the owner's word to deliver what
        it has (resume's options), which a page's Resume does not send: the pages offer it none, and
        its pause says what to run.
        """
        record = self._status(job_id)
        directory = self.state_root / "jobs" / job_id
        if record["status"] not in TERMINAL:
            from .job_runner import holding
            if holding(directory):
                record = {**record, "hold": {"requested": True, "takes_effect": _holds_at(directory)}}
        pause = _pause(directory)
        if record["status"] == "paused":
            record = {**record, "pause": pause,
                      "resume_available": record.get("resume_available") is True and not pause["awaiting"]}
        if record.get("resume_available") is True:
            config = _read(directory / "config.json")
            other = _other_runtime(config)
            if other or config.get("operation_contract_digest") != _operation_digest():
                # No plain resume is this code's to make, so none is offered. Where the code alone differs
                # (one operation contract), the owner's adopting resume continues the job here: the record
                # says so beside the withdrawn offer, and no page sends it (adopt_runtime_available).
                # Only of a job that has stopped: a record that still says its job can be resumed while a
                # worker runs it (a job that was just resumed) is offered nothing, since no resume takes it.
                record = {**record, "resume_available": False,
                          **({"adopt_runtime_available": True} if other and not _adoption_refused(config)
                             and record["status"] in {"failed", "cancelled", "paused"} else {})}
        # Running or stopped, what the job is to this session; the adopting resume only of a job that has stopped.
        elsewhere = other_code(self._code(directory), record.get("adopt_runtime_available") is True
                               and record["status"] in {"failed", "cancelled", "paused"})
        if elsewhere:
            record = {**record, "other_code": elsewhere}
        cleanup = record.get("cleanup_pending") is True
        budget = record["status"] == "paused" and pause["reason"] in ("budget_exhausted", "token_budget_exhausted")
        allowed = {"cancel": record["status"] not in ENDED | {"cancelling"} and record.get("phase") != "publishing",
                   "resume": record["status"] in {"failed", "cancelled", "paused"}
                   and record.get("resume_available") is True and not cleanup and not pause["awaiting"] and not budget,
                   "cleanup": cleanup}
        return {**record, "actions": [action for action, ok in allowed.items() if ok]}

    def _code(self, directory):
        """What a job's configuration says of the code it runs on (its ``runtime``), read again only when
        the configuration was written again: a status is read every few seconds while a page is open,
        and a configuration is megabytes. {} where it cannot be read, which names no code."""
        path, seen = directory / "config.json", self.__dict__.setdefault("_codes", {})
        try:
            stamp = path.stat()
            key = (stamp.st_mtime_ns, stamp.st_size)
            if seen.get(str(directory), (None,))[0] != key:
                seen[str(directory)] = (key, {"runtime": _read(path).get("runtime")})
            return seen[str(directory)][1]
        except (OSError, ValueError):
            return {}

    def _status(self, job_id):
        if not isinstance(job_id, str) or not JOB_ID.fullmatch(job_id):
            raise ValueError("Invalid job ID")
        path = self.state_root / "jobs" / job_id / "public.json"
        if not path.is_file():
            raise KeyError("Unknown job ID")
        # Reap finished owned workers without making execution depend on polling.
        for identity, process in list(self._workers.items()):
            if process.poll() is not None:
                self._workers.pop(identity, None)
        record = _read(path)
        if record["status"] not in TERMINAL and not _by_hand(path.parent):  # an owner's call by hand runs no worker
            resource = self._resource(path.parent)
            if resource:
                observed = self._backend.poll(resource["handle"], owner=resource["owner"])
                stale = observed["terminal"] or observed.get("worker_stopped", False)
                # A worker that is no process of this machine and lives by its heartbeat: where it runs
                # and how old the heartbeat is (LocalBackend.poll).
                record["executor"] = {"kind": self._backend.kind, "state": observed["state"],
                                      **({"worker": observed["elsewhere"]} if observed.get("elsewhere") else {})}
            else:
                stale = time.time() - path.stat().st_mtime > 5
            if stale:
                config = _read(path.parent / "config.json")

                def stopped(current):
                    if current["status"] in TERMINAL:
                        return None  # The worker saved its own terminal record first.
                    cancelling = (path.parent / "cancel.json").exists()
                    budget_expired = _window_spent(path.parent, config)
                    try:
                        mark = _read(path.parent / "cancel.json") if cancelling else {}
                        owners_cancel = cancelling and (mark.get("reason") != "budget_exhausted" or bool(mark.get("after_cancel")))
                    except (OSError, ValueError):
                        owners_cancel = cancelling
                    if (budget_expired and _has_checkpoint(path.parent) and not current.get("result")
                            and not owners_cancel and not _refused_for_good(path.parent)):
                        # Its time ran out and its worker is gone: the job waits for more, with what it
                        # has. Not one its owner cancelled, nor one whose resume was refused for a
                        # reason no budget mends: those end as they did before.
                        return _paused(current, _budget_pause("budget_exhausted", config, path.parent),
                                       waits_for="budget_exhausted")
                    if (config.get("runner_trial") is True and not cancelling and not budget_expired
                            and not _has_checkpoint(path.parent)):
                        from . import runner_trial
                        if runner_trial.interrupted(path.parent):
                            # Its worker is gone in the middle of the trial of the job's first step.
                            # Nothing was prepared, so the job waits as after a failed trial: a resume
                            # ends what the trial left running and makes the trial again.
                            return _paused(current, "The job's worker stopped during the trial of its runners, "
                                           "before anything was prepared. Resume the job (nanolize job-resume): "
                                           "what the trial left running is ended and the trial is made again.",
                                           waits_for="runner_trial_failed")
                    # A worker that is gone before the job's first checkpoint, with no cancellation and
                    # time left, was stopped in the freeze: the record says so and that nothing resumes
                    # it (FREEZE_INTERRUPTED). "No longer running" alone left the owner to try a resume.
                    # Only of a job that began its freeze, which starts with its worktree: one that never
                    # got a launch, or whose worker waited for its repository, was in no freeze.
                    interrupted = (not cancelling and not budget_expired and not _has_checkpoint(path.parent)
                                   and (path.parent / "worktree").exists())
                    return _with_event(
                        current,
                        "budget_exhausted" if budget_expired else "cancelled" if cancelling else "failed",
                        "The execution worker stopped during the freeze, before the contract was sealed."
                        if interrupted else "The execution worker stopped before final evidence was saved.",
                        "cancelled" if cancelling and not budget_expired else "failed",
                        error=FREEZE_INTERRUPTED if interrupted else "Execution worker is no longer running.",
                        resume_available=(not budget_expired and _has_checkpoint(path.parent)
                                   and _budget_remaining(path.parent, config) > 0),
                        **({"interrupted": "freeze"} if interrupted else {}),
                    )

                try:
                    record = _update_public(path.parent, stopped, timeout=RECORD_LOCK_TIMEOUT)
                except TimeoutError:
                    pass  # A stopped lock holder never hangs readers; the next poll retries.
            elif resource and not observed.get("elsewhere"):
                # Not of a worker that runs elsewhere: the deadline is a time of that machine's clock, which
                # this one may be ahead of, and that worker's own watchdog holds it (_guard). A reader an hour
                # ahead ended a job that had half an hour of its window left.
                config = _read(path.parent / "config.json")
                if time.time() >= _deadline(config):
                    def expire(current):
                        cancel = path.parent / "cancel.json"
                        if current["status"] in TERMINAL or (
                                cancel.is_file() and _read(cancel).get("reason") == "budget_exhausted"):
                            return None
                        # An owner's cancel that was there first stays on the mark: that job
                        # ends, it does not wait for more run time (cleanup, and the poll above).
                        _save(cancel, {"owner_profile": self._profile, "reason": "budget_exhausted",
                                       "requested_at": _now(), **({"after_cancel": True} if cancel.is_file() else {})})
                        return _with_event(current, "budget_exhausted",
                            "The total job deadline elapsed; waiting for owned compute shutdown confirmation.",
                            "cancelling", cleanup_pending=True, resume_available=False)

                    try:
                        record = _update_public(path.parent, expire, timeout=RECORD_LOCK_TIMEOUT)
                    except TimeoutError:
                        pass
        process = self._workers.get(job_id)
        if process is not None and record["status"] in TERMINAL:
            try:
                process.wait(timeout=0.2)
            except subprocess.TimeoutExpired:
                pass
            else:
                self._workers.pop(job_id, None)
        # Only this dedicated record is public; never return config/log paths.
        if record["status"] in TERMINAL:
            record = _refresh_report_publication(path.parent, record)
        return record


# Set when this process's main thread raises a stop it found itself (see _stopping and _worker).
_UNWINDING = threading.Event()


def _stopping(error):
    """``error``, a stop the caller raises. Raised in the main thread, it marks the stop as
    unwinding, so a job worker's SIGTERM handler, which the owner's cancellation sends right after
    cancel.json, raises no second stop into the cleanup this one runs (a round's or author's
    receipt, the job record)."""
    if threading.current_thread() is threading.main_thread():
        _UNWINDING.set()
    return error


def _guard(config):
    """Raise once the owner cancelled or the time budget ran out.

    A job worker's watchdog runs this every tick and stops the worker (see _worker);
    the pipeline itself checks only where it must tell a cancellation apart from
    another failure: a runner timeout, report hosting and the publication push.
    """
    directory = Path(config["job_dir"])
    if (directory / "cancel.json").exists():
        if _read(directory / "cancel.json").get("reason") == "budget_exhausted":
            raise _stopping(JobBudgetExceeded("The total job time budget was exhausted"))
        raise _stopping(JobCancelled("Owner requested cancellation"))
    if time.time() >= _deadline(config):
        raise _stopping(JobBudgetExceeded("The total job time budget was exhausted"))


def _frozen_unchanged(hashes):
    for name, digest in hashes.items():
        if not Path(name).is_file() or _sha256(name) != digest:
            raise CheckpointInvalid("Frozen evidence or checkpoint artifacts changed")


def _require_unified_config(config):
    if (config.get("selection", {}).get("schema_version") != 3
            or config.get("mode") != "rewrite" or config.get("scope_policy") != "explicit"):
        raise RuntimeIncompatible("Legacy execution cannot be resumed; refresh the graph and submit a new schema 3 rewrite")
    try:
        validate_selection(config["selection"], current=True)
    except ValueError as error:
        raise RuntimeIncompatible("Saved selection is not valid for this runtime: " + str(error)) from error


def _require_runtime_contract(config):
    """Refuse, before the job takes a step, a job that was submitted under another tool contract
    than this runtime's (its configuration's ``operation_contract_digest``).

    A sealed job of another contract was always refused when its checkpoint was validated, at
    once. One that had stopped before its seal has no checkpoint, and was taken up: frozen by
    this runtime's rules (a job of the version before the settle was settled with the new
    default, which is not what its owner reviewed), authored, compared and accepted, and refused
    only at its delivery, which validates the checkpoint: every author call was paid for a job
    that could not end. Such a job directory cannot go on under this runtime at all; what it
    holds can still be read (its plan by replan, a bundle, a verification, the knowledge
    compilation). The way on is a new submission of the same selection."""
    if config.get("operation_contract_digest") != _operation_digest():
        raise RuntimeIncompatible(
            "The job was submitted under another tool contract than this runtime's, so it cannot go on here, "
            "before its seal or after it: nothing was run. Submit the selection again with this version")


def _other_cut(job_dir, resumed=False):
    """Why this code cannot go on with the job in ``job_dir``: its plan in force says that its scopes are
    cut by a rule this code does not have (scopes.unknown_rule's words, with what the owner can do). None
    for a job without a plan yet, for one whose plan says nothing of its cut, and for one of this rule.

    ``resumed``: the words are for the owner's resume that would take the job onto this code. It is
    refused and leaves the job as it was, so the version that made the plan still resumes it. Without
    it they are the worker's, whose refusal ends the job: no resume continues it, on any version."""
    from . import scopes
    try:
        plan = _read(Path(job_dir) / "plan.json")
    except (OSError, ValueError, TypeError):
        return None
    stated = plan.get("scopes") if isinstance(plan, dict) else None
    if isinstance(stated, dict) and stated.get("rule") != scopes.RULE:
        return scopes.unknown_rule(stated.get("rule")) + (
            " So adopt_runtime does not continue the job here, and nothing of the job was changed. Resume it from a "
            "session on the version that made the plan, or start a new run" if resumed else
            " Nothing of the job was run, and no resume continues it from here. Submit the selection again")
    return None


def _require_known_cut(job_dir):
    """Refuse, before the job takes a step, a job whose plan in force says that its scopes are cut by a
    rule this runtime does not have (the plan's ``scopes``; _other_cut has the words).

    Such a plan is another version's: its scopes hold the files that version's rule gave them, and the
    job's authors wrote by them. This runtime cannot cut the plan, and must not cut it otherwise. Where
    the plan is cut, the refusal is a type that no reader of a plan takes for "no scopes"
    (scopes.UnknownRule); here the job is stopped before any of them reads it, as a job of another tool
    contract is (_require_runtime_contract), with no resume that would only repeat it. A job without a
    plan yet, and one whose plan says nothing of its cut, go on.

    This is the last line. Such a plan reaches this code only through its owner's resume of a job of
    other code under the same operation contract (adopt_runtime), and that resume is refused where it
    is judged (_resume), with the job left as it was for the version that made its plan. A worker meets
    such a job only where its plan came to state the rule some other way, and its words promise no
    resume: this refusal ends the job as every RuntimeIncompatible does."""
    refused = _other_cut(job_dir)
    if refused:
        raise RuntimeIncompatible(refused)


_CHECKPOINT_RECORD = re.compile(r"[0-9]+-(?:frozen|edited|verified)\.json\Z")
_CONTROL_FEEDBACK = rewrite.CONTROL + "/feedback.json"


def _checkpoint(config, phase, frozen_hashes, attempt, artifacts=(), *, progress=None, control_feedback=None):
    """Seal one crash-consistent resume point.

    Mutable progress is embedded in the record (schema 2) instead of sealing the
    working copy, which changes before the next checkpoint; recovery rewrites it.
    ``control_feedback`` names a sealed job-private file that becomes the author's
    feedback.json only after this record is committed (see _install_control_feedback).
    The record commits in three atomic steps: history copy, seal naming it, then
    checkpoint.json. Recovery completes a commit interrupted between them.
    """
    directory = Path(config["job_dir"])
    if progress is None:
        progress = _progress(config)
    _save(directory / stages.STATE, progress)
    artifacts = [*artifacts, *stages.artifacts(directory, progress), *_best_artifacts(directory, progress)]
    if control_feedback is not None:
        artifacts.append(control_feedback)
    mapping = directory / "report-mapping.json"
    if phase != "frozen" and mapping.is_file():
        # The next attempt rewrites this file after a frozen checkpoint; the last
        # verified attempt's own copy stays sealed through stages.artifacts.
        artifacts.append(mapping)
    extra = _file_hashes(artifacts)
    authoring = directory / "authoring"
    # Frozen checkpoints precede an author call: unverified drafts are not bound
    # (and may be unreadable rejected output); control inputs always are.
    files = rewrite.control_snapshot(authoring) if phase == "frozen" else rewrite.authoring_snapshot(authoring)
    record = {"schema_version": 2, "phase": phase, "attempt": attempt,
              "job_id": config["job_id"], "owner_profile": config["owner_profile"],
              "base_commit": config["base_commit"], "manifest_sha256": config["selection"]["manifest_sha256"],
              "selection_sha256": records.digest(config["selection"]),
              "operation_contract_digest": config["operation_contract_digest"],
              "frozen_hashes": frozen_hashes, "candidate_tree": _candidate_tree(directory / "worktree"),
              "artifact_hashes": extra, "created_at": _now(), "progress": copy.deepcopy(progress)}
    if control_feedback is not None:
        digest = extra[str(Path(control_feedback))]
        record["control_feedback"] = {"source": str(control_feedback), "sha256": digest,
                                      "previous_sha256": files.get(_CONTROL_FEEDBACK)}
        files[_CONTROL_FEEDBACK] = digest
    record["authoring_files"] = files
    name = str(attempt) + "-" + phase + ".json"
    _save(directory / "checkpoints" / name, record)
    _save(directory / "checkpoint-seal.json", {"sha256": records.digest(record), "record": name})
    _save(directory / "checkpoint.json", record)
    return record


def _committed_checkpoint(directory):
    """The committed checkpoint record, read without writing anything.

    Returns ``(record, interrupted)``: ``interrupted`` means a crash came between
    the seal and checkpoint.json (see _checkpoint), so recovery installs the sealed
    history record. A record that matches no seal can never be trusted again.
    """
    directory = Path(directory)
    try:
        seal = _read(directory / "checkpoint-seal.json")
        record_path = directory / "checkpoint.json"
        if record_path.is_file():
            record = _read(record_path)
            if records.digest(record) == seal.get("sha256"):
                return record, False
        name = seal.get("record")
        if isinstance(name, str) and _CHECKPOINT_RECORD.fullmatch(name):
            candidate = directory / "checkpoints" / name
            if candidate.is_file():
                record = _read(candidate)
                if records.digest(record) == seal.get("sha256"):
                    return record, True
    except (FileNotFoundError, ValueError) as error:
        raise CheckpointInvalid("Checkpoint integrity changed") from error
    raise CheckpointInvalid("Checkpoint integrity changed")


def _check_checkpoint_identity(config, record):
    """Read-only identity checks shared by recovery (before any write) and validation."""
    for field, expected in (("job_id", config["job_id"]), ("owner_profile", config["owner_profile"]),
                            ("base_commit", config["base_commit"]),
                            ("manifest_sha256", config["selection"]["manifest_sha256"]),
                            ("selection_sha256", records.digest(config["selection"])),
                            ("operation_contract_digest", config["operation_contract_digest"])):
        if record.get(field) != expected:
            raise CheckpointInvalid("Checkpoint identity changed: " + field)
    if config["operation_contract_digest"] != _operation_digest():
        raise RuntimeIncompatible("Checkpoint tool contract is incompatible with this runtime")
    if record.get("phase") not in {"frozen", "edited", "verified"}:
        raise CheckpointInvalid("Unsupported checkpoint phase")
    if record.get("schema_version") != 2 or not isinstance(record.get("progress"), dict):
        raise CheckpointInvalid("Unsupported checkpoint schema or missing progress")


def _pending_control_feedback(directory, record):
    """Feedback bytes ``record`` sealed that feedback.json still lacks, or None.

    Read-only; any other feedback content is refused.
    """
    pending = record.get("control_feedback")
    if not pending:
        return None
    target = directory / "authoring" / _CONTROL_FEEDBACK
    current = _sha256(target) if target.is_file() else None
    if current == pending["sha256"]:
        return None
    if current != pending.get("previous_sha256"):
        raise CheckpointInvalid("Rewrite authoring contract, knowledge or feedback changed; refusing to resume")
    source = Path(pending["source"])
    if not source.resolve().is_relative_to(directory.resolve()):
        raise CheckpointInvalid("Sealed author feedback must stay in the private job directory")
    try:
        data = source.read_bytes()
    except FileNotFoundError as error:
        raise CheckpointInvalid("Frozen evidence or checkpoint artifacts changed") from error
    if hashlib.sha256(data).hexdigest() != pending["sha256"]:  # The bytes recovery writes.
        raise CheckpointInvalid("Frozen evidence or checkpoint artifacts changed")
    return data


def _install_control_feedback(directory, record):
    """Finish writing author feedback sealed by ``record``; refuse any other content."""
    data = _pending_control_feedback(directory, record)
    if data is not None:
        # The temporary file stays outside the authoring tree, which checkpoints snapshot.
        records.write_bytes(directory / "authoring" / _CONTROL_FEEDBACK, data, temporary_dir=directory)


def _rewind_target(config, record):
    """Read-only checks that the checkpoint commit exists on this job's own branch."""
    worktree = Path(config["job_dir"]) / "worktree"
    if _text_git(worktree, "symbolic-ref", "--short", "HEAD") != config["branch"]:
        raise CheckpointInvalid("Checkpoint branch ownership changed")
    tree = record.get("candidate_tree")
    if (not isinstance(tree, dict) or not isinstance(tree.get("head"), str)
            or not re.fullmatch(r"[0-9a-f]{40,64}", tree["head"]) or not isinstance(tree.get("files"), dict)):
        raise CheckpointInvalid("Checkpoint candidate commit is invalid")
    if _git(worktree, "cat-file", "-e", tree["head"] + "^{commit}", check=False).returncode:
        raise CheckpointInvalid("Checkpoint candidate commit is unavailable")
    return worktree, tree


def _rewind_worktree(config, record):
    """Return this job's own worktree to its checkpoint's candidate commit.

    The worktree and its branch belong to the job, never to the caller, so a reset
    is allowed. It discards an unaccepted attempt's integration (rejected, or
    interrupted before its edited checkpoint) and whatever a killed check or
    verification left behind. Edited and verified checkpoints seal a clean commit,
    so their candidate is restored exactly. Only files absent from the checkpoint
    are removed; ignored files, private state and runtime caches are kept.
    """
    worktree, tree = _rewind_target(config, record)
    # A killed worker can leave Git's index lock; no worker runs during recovery.
    lock = worktree / _text_git(worktree, "rev-parse", "--git-path", "index.lock")
    lock.unlink(missing_ok=True)
    _git(worktree, "reset", "--quiet", "--hard", tree["head"])
    empty_submodules(worktree)  # Git lists nothing that lies in a submodule's directory, so no line below sees it
    kept = set(tree["files"])
    names = _git(worktree, "ls-files", "--others", "--exclude-standard", "-z").stdout.decode().split("\0")
    for name in filter(None, names):
        if name in kept or _private_or_cache(name):
            continue
        path = worktree / name
        if path.is_symlink() or path.is_file():
            path.unlink()
            for parent in path.parents:
                if parent == worktree or any(parent.iterdir()):
                    break
                parent.rmdir()


def _recoverable_checkpoint(config, *, recovering=True):
    """Read-only checks that refuse a checkpoint for good, made before anything is written.

    The seal, identity, tool contract, sealed evidence, branch, candidate commit and
    author controls. Returns ``(record, interrupted, feedback)``: while ``recovering``,
    an interrupted checkpoint commit and sealed feedback still pending are accepted
    (see _committed_checkpoint and _pending_control_feedback); validation accepts neither.
    """
    directory = Path(config["job_dir"])
    record, interrupted = _committed_checkpoint(directory)
    if interrupted and not recovering:
        raise CheckpointInvalid("Checkpoint integrity changed")
    _check_checkpoint_identity(config, record)
    _frozen_unchanged({**record["frozen_hashes"], **record["artifact_hashes"]})
    _rewind_target(config, record)
    feedback = _pending_control_feedback(directory, record) if recovering else None
    control = rewrite.control_snapshot(directory / "authoring")
    if feedback is not None:
        control[_CONTROL_FEEDBACK] = record["control_feedback"]["sha256"]
    if control != {name: digest for name, digest in record["authoring_files"].items()
                   if rewrite.is_control_input(name)}:
        raise CheckpointInvalid("Rewrite authoring contract, knowledge or feedback changed; refusing to resume")
    return record, interrupted, feedback


def _recover_checkpoint(config):
    """Return job-owned state to the sealed checkpoint, then validate it strictly.

    After the read-only refusals (see _recoverable_checkpoint) it completes an
    interrupted checkpoint commit, restores embedded progress, finishes a pending
    feedback write, gives the author a fresh Git repository again if a killed call
    left history in it, and returns the worktree to the checkpoint's candidate commit
    (for every phase, so a kill during checks or verification stays resumable), and a
    controller job's original worktree to the tree its state head sealed (_rewind_original).
    """
    from .job_tools.contract import reconcile
    from .source_reference import clear_job
    reconcile(config["job_dir"])  # an unsealed change of contract is undone before anything is checked
    clear_job(config["job_dir"])  # original files a killed author call left behind, in any of the job's workspaces
    from . import check_executor
    check_executor.reap(config)  # batches a killed worker left with the scheduler
    record, interrupted, feedback = _recoverable_checkpoint(config)
    directory = Path(config["job_dir"])
    if interrupted:
        _save(directory / "checkpoint.json", record)
    _save(directory / stages.STATE, record["progress"])
    if feedback is not None:
        records.write_bytes(directory / "authoring" / _CONTROL_FEEDBACK, feedback, temporary_dir=directory)
    authoring = directory / "authoring"
    if authoring.is_dir() and not authoring.is_symlink() and _authoring_repository_problem(authoring):
        _reset_authoring_repository(authoring)
    _rewind_worktree(config, record)
    from .job_tools import freeze, ledger
    sealed = ledger.head(record["progress"]).get("original")
    if sealed and (directory / freeze.ORIGINAL).is_dir():  # the separate layout's, sealed by create_workspace
        _rewind_original(directory / freeze.ORIGINAL, sealed["commit"])
    return _validate_candidate(config, record)


def _rewind_original(root, commit):
    """Return a controller job's original worktree ``root`` to ``commit``, the commit its state head
    sealed, as _rewind_worktree returns the candidate's: tracked files as committed, and every
    untracked, non-ignored file removed but nanolize's private state and runtime caches.

    The sealed tree holds no other file: the original's checks, preparation and baselines may
    write only ignored and private files there (job_tools.freeze.original_root). One that was
    stopped half way (a cancel, the budget, a crash, a killed recipe) may have left one it was
    going to remove, and every later use of the original refused it for good. What ran on the
    changed tree was never kept: its seal is checked before an original is used, and a capture
    or a comparison during which it changed keeps nothing (baseline_guard). Ignored files (a
    preparation's build outputs) stay; a baseline that observed others is not reused (the guard)."""
    lock = root / _text_git(root, "rev-parse", "--git-path", "index.lock")
    lock.unlink(missing_ok=True)  # a killed worker can leave Git's index lock; no worker runs now
    _git(root, "reset", "--quiet", "--hard", commit)
    empty_submodules(root)  # what a check or a recipe left in a submodule's directory, which Git does not list
    names = _git(root, "ls-files", "--others", "--exclude-standard", "-z").stdout.decode().split("\0")
    for name in filter(None, names):
        path = root / name
        if _private_or_cache(name) or not (path.is_symlink() or path.is_file()):
            continue
        path.unlink()
        for parent in path.parents:
            if parent == root or any(parent.iterdir()):
                break
            parent.rmdir()


def _validate_checkpoint(config):
    """Strictly validate the committed checkpoint and its candidate (before delivery or publication)."""
    return _validate_candidate(config, _recoverable_checkpoint(config, recovering=False)[0])


def _validate_candidate(config, record):
    """The original source, candidate, author output and evidence still match ``record``."""
    directory = Path(config["job_dir"])
    worktree, authoring = _job_worktree(config), directory / "authoring"
    _original(config)
    tree = _candidate_tree(worktree)
    if tree != record["candidate_tree"]:
        raise CheckpointInvalid("Checkpoint candidate resource bytes changed; refusing to resume")
    if record["phase"] in {"edited", "verified"} and not tree["tracked_clean"]:
        raise CheckpointInvalid("Checkpoint working tree differs from its candidate commit")
    # A frozen checkpoint precedes an unfinished authoring attempt: generated
    # drafts are unverified and may have changed before cancellation. Frozen
    # contract/oracle hashes still apply. Once integrated, exact authored
    # bytes are part of the edited/verified candidate and cannot drift. What a
    # runner wrote beside the control inputs is neither (a record sealed before
    # it was left out still names it).
    sealed = {name: digest for name, digest in record["authoring_files"].items() if not rewrite.runner_output(name)}
    if record["phase"] != "frozen" and rewrite.authoring_snapshot(authoring) != sealed:
        raise CheckpointInvalid("Rewrite authoring checkpoint changed; refusing to resume")
    _authoring_repository(authoring)
    baseline = _read(directory / "baseline-result.json")
    original = checks_api._load_baseline(Path(baseline["original_baseline_path"]))
    # In a job whose own preparation builds its trees, a program a recipe builds is no frozen input of the
    # candidate (verification.held_inputs): its worktree holds a build of its own, or, after a build that
    # failed, none. Before, a candidate whose build did not link ended the job here.
    from .job_tools import builds
    frozen = checks_api.held_inputs(original["verification_inputs"]) if builds(config) else original["verification_inputs"]
    if checks_api._refresh_inputs(worktree, frozen) != frozen:
        raise CheckpointInvalid("Checkpoint verification inputs changed")
    if config.get("strategy", {}).get("name") != "controller":
        # In a controller job an unusable baseline is an observation (job_tools.freeze), and a
        # contract's baseline is a ledger artifact the comparison binds; nothing here judges it.
        _require_behavior_baseline(config, baseline)
    if record["phase"] == "verified":
        _load_installation(config, record["attempt"])
    return record


def _checks_phase(root, checks, paths, destination, *, on_node=False, manifest=None):
    """Run the owner's ``checks`` in order until one does not pass, and save what was seen; returns
    whether all passed. One its owner excluded because it cannot be executed here
    (check_executor.EXCLUDED) did not run: it neither passes nor ends the run, and ``all_passed``
    is of the others, as for a run of the delivery checks (job_tools.verify._run). A preparation
    recipe that did not run so is no failed preparation. The same holds of a delivery check
    whose batch got no GPU on a compute node (check_executor.NO_GPU; NOT_RUN_HERE names both).

    ``on_node``: they run where the job's checks run (the owner's delivery checks: evidence about
    the candidate, like the comparison). Preparation recipes run here, where the worker runs: they
    may need the network, which a compute node need not have. ``manifest``: the job's, whose
    asset and cache directories each check inherits where it names none (scoped.with_directories)."""
    from .check_executor import EXCLUDED, NOT_RUN_HERE
    expanded = checks_api._checks(_replace(copy.deepcopy(checks), paths)) if checks else []
    expanded = [scoped.with_directories(manifest, check) for check in expanded]
    if on_node:
        results = checks_api.run_each(root, expanded, list(range(len(expanded))))
    else:
        results = []
        for check in expanded:
            # A recipe may fetch what the project needs: it keeps the network where it runs confined
            # (check_sandbox), unless it says otherwise. The rest of the sandbox holds for it.
            result = checks_api._run_check(root, {"network": True, **check})
            results.append(result)
            if result["status"] != "passed" and result.get("reason") != EXCLUDED:
                break
    passed = all(item["status"] == "passed" or item.get("reason") in NOT_RUN_HERE for item in results)
    _save(destination, {"results": results, "all_passed": passed})
    return passed


def job_branch(runner_argv, job_id):
    """The branch the job ``job_id`` commits its result on, for the author command ``runner_argv``:
    ``claude/nanolize-<job id>`` for nanolize's Claude Code adapters, ``agy/nanolize-<job id>`` for
    nanolize's Antigravity CLI adapters, ``pi/nanolize-<job id>`` for nanolize's Pi adapters,
    ``omp/nanolize-<job id>`` for nanolize's OMP adapters, and ``codex/nanolize-<job id>``
    otherwise, as it always was (Codex is the default author, and a command nanolize does not know
    is not named after)."""
    from .runners import started_module
    started = started_module(list(runner_argv))
    module = started["module"] if started else ""
    if module.startswith("nanolize.runners.claude_"):
        return BRANCH_PREFIXES[1] + job_id
    if module.startswith("nanolize.runners.agy_"):
        return BRANCH_PREFIXES[2] + job_id
    if module.startswith("nanolize.runners.pi_"):
        return BRANCH_PREFIXES[3] + job_id
    if module.startswith("nanolize.runners.omp_"):
        return BRANCH_PREFIXES[4] + job_id
    return BRANCH_PREFIXES[0] + job_id


def _authoring_repository_problem(root):
    """How the author's repository stopped being the fresh one nanolize made, or None.

    It must hold no commits, references, remotes or links to other repositories;
    nanolize commits verified output itself, in the job's own worktree. The repository lies in
    the workspace the author writes, and Git reads a repository's settings before it does
    anything (repository.run_git says what they can do), so it is read here as the files it
    is made of and Git is never run on it. What cannot be read that way is a problem too: the
    repository is then made anew (_reset_authoring_repository).
    """
    root = Path(root)
    git_dir = root / ".git"
    if git_dir.is_symlink() or not git_dir.is_dir():
        return "replaced or removed its .git directory"
    for name, problem in (("objects/info/alternates", "linked another Git object store"),
                          ("commondir", "linked another Git repository")):
        if (git_dir / name).exists() or (git_dir / name).is_symlink():
            return problem
    if (git_dir / "objects").is_symlink():
        return "linked another Git object store"
    try:
        return _authoring_metadata_problem(git_dir)
    except (OSError, ValueError, zlib.error):
        return _UNREADABLE


_UNREADABLE = "left Git metadata nanolize cannot read"
_GIT_SECTION = re.compile(r"\s*\[\s*([A-Za-z0-9.-]+)")
_GIT_OBJECT = re.compile(r"[0-9a-f]{38}(?:[0-9a-f]{24})?\Z")


def _plain_file(path, limit):
    """The bytes of the plain file ``path`` (no link), at most ``limit``; None when there is none."""
    if path.is_symlink():
        raise ValueError("a link in the repository")
    if not path.exists():
        return None
    if not path.is_file() or path.stat().st_size > limit:
        raise ValueError("not a file Git made")
    return path.read_bytes()


def _entries(directory):
    with os.scandir(directory) as found:
        return list(found)


def _authoring_metadata_problem(git_dir):
    """The problem with the references, settings and objects of the repository directory ``git_dir``,
    or None. Raises where a file is not what a fresh repository holds (the caller's problem too)."""
    head = (_plain_file(git_dir / "HEAD", 4096) or b"").decode("utf-8", "replace").strip()
    if (git_dir / "reftable").exists() or (git_dir / "refs").is_symlink() or not (git_dir / "refs").is_dir():
        return _UNREADABLE
    references = set()
    for directory, names, files in os.walk(git_dir / "refs", followlinks=False):
        linked = [name for name in names if os.path.islink(os.path.join(directory, name))]
        references.update(Path(directory, name).relative_to(git_dir).as_posix() for name in files + linked)
    packed = _plain_file(git_dir / "packed-refs", 64 * 1024 * 1024) or b""
    for line in packed.decode("utf-8", "replace").splitlines():
        if line.strip() and line[0] not in "#^":
            references.add(line.split(" ", 1)[-1].strip())
    if not head.startswith("ref:"):
        return "added Git commits" if re.fullmatch(r"[0-9a-f]{40}(?:[0-9a-f]{24})?", head) else _UNREADABLE
    if head[len("ref:"):].strip() in references:
        return "added Git commits"
    if references:
        return "added Git references"
    # A remote: a section of the settings, or a file in the places older Gits kept them. A section that
    # takes settings from another file counts: what it names would be read wherever it lies.
    settings = (_plain_file(git_dir / "config", 4 * 1024 * 1024) or b"").decode("utf-8", "replace").lstrip("\ufeff")
    sections = {match.group(1).lower().split(".")[0]
                for match in map(_GIT_SECTION.match, settings.splitlines()) if match}
    if sections & {"remote", "include", "includeif"}:
        return "added a Git remote"
    for name in ("remotes", "branches"):
        if (git_dir / name).is_symlink() or (git_dir / name).is_dir() and _entries(git_dir / name):
            return "added a Git remote"
    # Objects: a file the author added is one, a commit or a tag is not the author's to make. Packed
    # objects do not say what they are without reading the pack; a fresh repository has none.
    objects = git_dir / "objects"
    if not objects.is_dir():
        return _UNREADABLE
    for entry in _entries(objects):
        if entry.is_symlink():
            return _UNREADABLE
        if entry.name == "pack":
            if _entries(entry.path):
                return "packed its Git objects"
        elif re.fullmatch(r"[0-9a-f]{2}", entry.name) and entry.is_dir(follow_symlinks=False):
            for item in _entries(entry.path):
                if not _GIT_OBJECT.match(item.name):
                    continue  # a temporary file of an interrupted write
                if item.is_symlink() or not item.is_file(follow_symlinks=False):
                    return _UNREADABLE
                with open(item.path, "rb") as stream:
                    kind = zlib.decompressobj().decompress(stream.read(256), 16).split(b" ", 1)[0]
                if kind in {b"commit", b"tag"}:
                    return "added Git commits"
                if kind not in {b"blob", b"tree"}:
                    return _UNREADABLE
    return None


def _authoring_repository(root):
    problem = _authoring_repository_problem(root)
    if problem is not None:
        raise AuthoringRepositoryChanged("Rewrite runner " + problem)


def _reset_authoring_repository(root):
    """Give the author a fresh repository again, keeping the files it wrote.

    The authoring repository belongs to the job and holds no history by design,
    so dropping its Git metadata (commits, references, remotes, links) loses
    nothing nanolize relies on. A linked or pointer ``.git`` is removed without
    being followed out of the workspace.
    """
    root = Path(root)
    git_dir = root / ".git"
    if git_dir.is_symlink() or (git_dir.exists() and not git_dir.is_dir()):
        git_dir.unlink()
    elif git_dir.is_dir():
        # Runner-made read-only directories must not block the removal.
        os.chmod(git_dir, 0o700)
        for directory, names, _ in os.walk(git_dir):
            for name in names:
                path = os.path.join(directory, name)
                if not os.path.islink(path):
                    os.chmod(path, 0o700)
        shutil.rmtree(git_dir)
    rewrite.init_authoring_repository(root)


_NAME_CHARACTER = re.compile(r"[A-Za-z0-9._-]")
# Path-like runs inside one argument: separators of option values, lists and quoting split them.
_PATH_TOKEN = re.compile(r"[^\s\"'=:,;()\[\]{}<>|&]+")


def _mentions_path(text, path):
    """Whether ``text`` names ``path`` or something beneath it, compared by whole segments.

    ``path`` is absolute, so every occurrence starts at a segment boundary. An occurrence
    followed by a POSIX portable filename character is a longer name beside it, such as
    ``repo-nanolize`` for ``repo``, and does not count. Anything else after it (the end,
    ``/``, a quote or a separator) does, so the guard errs toward refusing.
    """
    start = text.find(path)
    while start >= 0:
        end = start + len(path)
        if end == len(text) or not _NAME_CHARACTER.match(text, end):
            return True
        start = text.find(path, start + 1)
    return False


def _runner_argv_exposes(argv, config, cwd, authoring=None):
    """Whether runner arguments reach the original checkout or private job state.

    Refused: the original root, anything beneath it or an ancestor of it; the
    jobs directory (every job's worktree, plan and baseline), anything beneath it
    or an ancestor of it; and in the same way everything else the harness names as
    private for the job's sessions (codex_boundary.private_paths: beside the jobs
    of a review's state its reviews, its run pages and the stored structure
    indexes, which hold the names and signatures of the whole original; the
    directory of the job's temporary trees; a pair partner's state and
    repository). Excepted is the authoring workspace the runner works
    in (``authoring``: this job's own by default, or one of its implementation workspaces). Path-like
    runs are normalized (``.``/``..``, repeated slashes, ``~``, symbolic links)
    and relative ones resolve from the runner's working directory, so aliases
    such as ``/w/./repo``, ``..`` or ``--add-dir=/w`` count. Whole-segment text
    matches of the raw arguments (see _mentions_path) still apply as well: for the
    original root and the job's worktree, and for the structure indexes of the job's
    state (job_structure.stores) with the whole reports of its plans' scope checks
    beside them (scope_check.PLAN_REPORTS), so that one glued to an option
    (``-I/state/code-index``), which is no path-like run by itself, counts too.
    Those two are looked for at their real places, and for a fork in the state
    of the job it was forked from (a fork reads no store itself). An argument
    that glues one to an option and names it through a symbolic link is not
    found: the text cannot be searched for a name nobody gave.
    """
    from . import codex_boundary, job_structure, scope_check
    root, job_dir = Path(config["root"]), Path(config["job_dir"])
    fork = config.get("fork_of")
    states = [job_dir, *([fork["job_dir"]] if isinstance(fork, dict) and isinstance(fork.get("job_dir"), str) else [])]
    stores = list(dict.fromkeys(store for directory in states for store in job_structure.stores(directory)))
    named = (root, job_dir / "worktree", *stores, *(store.parent / scope_check.PLAN_REPORTS for store in stores))
    if any(_mentions_path(item, str(path)) for path in named for item in argv):
        return True
    authoring = Path(authoring) if authoring else job_dir / "authoring"
    guarded = (root, job_dir.parent, *map(Path, codex_boundary.private_paths(config)))
    for item in argv:
        for token in _PATH_TOKEN.findall(item):
            if not (token.startswith(("/", "~")) or token in {".", ".."} or "/" in token):
                continue
            path = Path(os.path.expanduser(token))
            path = Path(os.path.normpath(path if path.is_absolute() else Path(cwd) / path))
            candidates = {path}
            try:
                candidates.add(path.resolve())
            except (OSError, RuntimeError):
                pass
            for candidate in candidates:
                if candidate.is_relative_to(authoring):
                    continue
                if any(candidate.is_relative_to(base) or base.is_relative_to(candidate) for base in guarded):
                    return True
    return False


# How long before the time an author process is given (RUNNER_DEADLINE) its runner may end a session
# of its own to hand in its usage, never more than a fifth of the call's time: runners.claude_author
# stops its session that early (EARLY), and its exit status TIME_LIMITED is then nanolize's limit too.
REPORTING_SECONDS = 300


class TimeLimited(int):
    """The exit status TIME_LIMITED of an author call that was stopped at nanolize's time limit (see
    _author_process): an int as every exit status is, which tells it from the same status when a
    runner ends with it for a reason of its own. Only such a call can be given back to the owner's
    limits (job_tools.authoring.uncounted)."""


def reporting_time(limit):
    """How long before the end of a call given ``limit`` seconds its runner may stop by itself and
    still be stopped at nanolize's time limit (REPORTING_SECONDS, a fifth of the call at most; one
    second more for the two clocks)."""
    return min(REPORTING_SECONDS, max(0, limit) / 5) + 1


def timing_note(config):
    """The lines an author's prompt has about timing (rewrite.author_prompt's ``performance``), or None
    for a job that tells its authors nothing of it (performance.told): the line of the designed
    benchmarks where one of them is a criterion, and the line of the project's own benchmark
    commands where a number of one is, with each such number by its name and which way is better
    (by command where the job has several)."""
    from . import performance, prompts
    said = performance.told(config)
    if not said:
        return None
    lines = [prompts.text("author.prompt.performance")] if said["designed"] else []
    if said["commands"]:
        several = len(said["commands"]) > 1
        lines.append(prompts.render("author.prompt.performance.commands", numbers="; ".join(
            (row["id"] + ": " if several else "") + ", ".join(
                f"{number['name']} ({number['direction']} is better)" for number in row["numbers"])
            for row in said["commands"])))
    return "\n".join(lines)


def _run_runner(config, deadline, *, authoring=None, log_path=None, mode=None, session=False):
    """Call the owner's author once in the job's authoring workspace (or another one of the job,
    such as an implementation workspace), stopping it at ``deadline`` (an epoch time) or after
    runner_timeout; returns its exit status, a TimeLimited when the call was stopped at that time
    limit (see _author_process).

    For the length of the call the author may read the original's files of what the call is for
    (source_reference): they are lent here, for every call of every kind, and leave with the
    author. ``mode``: the call's mode where its caller knows it, for the record of what was lent.
    ``session``: the call is one session of a first implementation written scope by scope, whose
    scope its caller wrote into the control directory (job_tools.authoring._sessions): its prompt
    says so, and it is lent that scope's files. No other call reads that file."""
    authoring = Path(authoring) if authoring is not None else Path(config["job_dir"]) / "authoring"
    log_path = Path(log_path) if log_path is not None else Path(config["job_dir"]) / "runner.log"
    _authoring_repository(authoring)
    paths = rewrite.runner_paths(authoring)
    strategy = config.get("strategy", {})
    from . import original_overlap, performance, pair as pairs
    from .job_tools.authoring import build_note
    prompt = rewrite.runner_prompt(
        paths, controller=strategy.get("name") == "controller",
        # Once the job tells its authors that their files are compared with the original: the limits.
        overlap=original_overlap.prompt_note(config, _progress(config)),
        # A job whose contract holds a performance criterion says so to every author, and which numbers of the
        # project's own command they are. One that holds its candidates to none (its project declares no
        # performance, or none of what it declares can be measured) says nothing of it.
        performance=timing_note(config), session=session,
        # What the job builds of the files its authors hand in, and what a save refuses for it (job_tools.authoring).
        build=build_note(config),
        # The authors of a job of a local pair are told to leave other processes alone, as its other sessions are.
        beside=pairs.here(config))
    protected_inputs = rewrite.control_snapshot(authoring)
    argv = _replace(config["runner_argv"], paths)
    if _runner_argv_exposes(argv, config, paths["worktree"], authoring):
        # The argv is frozen owner configuration, so resuming could never change this.
        raise RunnerArgvRefused("Rewrite runner argv must not expose original or verifier workspace paths")
    from . import source_reference
    # The original's files of the capabilities this call is for: in the control directory only while
    # this author runs (source_reference).
    reference = source_reference.provide(config, authoring, mode=mode, session=session)
    # What the feedback of this call states of failed assertions is noted like the files it reads.
    from . import assertion_feedback
    assertion_feedback.record(config, authoring)
    offset, started, code = log_path.stat().st_size if log_path.is_file() else 0, time.monotonic(), None
    try:
        code = _run_author(config, deadline, authoring, log_path, paths, prompt, protected_inputs, argv)
        return code
    finally:
        try:
            _record_usage(config, authoring, _runner_usage(log_path, offset), time.monotonic() - started, code)
        except OSError as error:
            # A usage line that cannot be written (a full disk) loses a number, not the call. The
            # job says so where it still can: a token limit then counts this call as nothing.
            try:
                _event(Path(config["job_dir"]), "refactoring", "The usage of an author call could not be recorded ("
                       + type(error).__name__ + "); the job's token count leaves it out.")
            except Exception:
                pass
        finally:
            unchanged = source_reference.withdraw(authoring, reference)  # always: the files leave with the author
            _close_reference(config, authoring, reference, log_path, offset)
        if not unchanged and sys.exc_info()[0] is None:
            raise CheckpointInvalid("Rewrite runner changed the read-only original files it was given to read")


_REFERENCE_COMMANDS = {"command_execution"}  # the items of codex's own event stream that run a command


def _reference_opened(log_path, offset, record):
    """How many of the files an author call was lent (``record``: source_reference.provide's) its
    session opened, as the call's own output after ``offset`` says it; None when it does not say.

    A runner of nanolize's own counts them from its session's event stream and says so in one event
    (runners.REFERENCE_OPENED: runners.claude_author; its last such event counts, it is the whole
    call's). Codex's own stream, where the owner's command asks for JSON events, is read here: a
    lent file counts once a command the session ran names it, each command read from the
    workspace (runners.named_references). Both count what the session's commands named to
    something that shows what a file holds: its path, a pattern or a directory over it, a name
    after a cd into the lent directory; a command that only lists or sizes names nothing. That is
    no measurement of what was read (named_references says where it is too high and too low). An
    owner's own runner writes neither, and its calls are on record with None."""
    if record is None:
        return None
    from .runners import REFERENCE_OPENED, named_references
    said, named, commands, lent = None, set(), False, sorted(record["sha256"])
    try:
        with Path(log_path).open("rb") as log:
            log.seek(offset)
            for raw in log:
                if not raw.startswith(b"{"):
                    continue
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                if not isinstance(event, dict):
                    continue
                if event.get("type") == REFERENCE_OPENED and type(event.get("opened")) is int and event["opened"] >= 0:
                    said = event["opened"]
                item = event.get("item")
                if isinstance(item, dict) and item.get("type") in _REFERENCE_COMMANDS and isinstance(item.get("command"), str):
                    commands = True
                    named_references(item["command"], lent, named)
    except OSError:
        return None
    return said if said is not None else len(named) if commands else None


def _close_reference(config, authoring, record, log_path, offset):
    """Add to the record of what an ended author call was lent how many of the files its session
    opened and how much of the workspace's drafts then repeated the original (source_reference.close).
    A number that cannot be had stays None, and a call that is ending with an error (a stop of the
    job among them) is measured nothing: its record keeps what was lent."""
    if record is None or sys.exc_info()[0] is not None:
        return
    from . import original_overlap, source_reference
    opened = percent = None
    try:
        opened = _reference_opened(log_path, offset, record)
        drafts = _draft_files(authoring)
        found = original_overlap.measure(config, authoring, drafts) if drafts else None
        told = original_overlap.numbers(config, found) if found else None
        percent = told.get("percent") if isinstance(told, dict) else None
    except WORKER_STOPS:
        raise  # the job's own stop, raised wherever its worker is: never taken for a number that is missing
    except Exception:
        pass  # a count that cannot be had is no failure of the author call that has just ended
    source_reference.close(config, record, opened=opened, overlap_percent=percent)


def _run_author(config, deadline, authoring, log_path, paths, prompt, protected_inputs, argv):
    """The author process of _run_runner: started, bounded and checked for changed frozen inputs.

    ``argv`` is the owner's command, which the argv guard has seen. What runs is that command as
    nanolize starts a session (codex_boundary.launch): a ``codex exec`` in a sandbox mode reads
    neither the job's state nor the original repository nor the agents' saved sessions, and gets
    a temporary directory of its own beside the workspace, which goes when the call ends. A runner
    of nanolize's own is told what the harness names as private (codex_boundary.environment)."""
    from . import codex_boundary
    private = codex_boundary.private_paths(config)
    environment = {**_worker_environment(scheduler=False), **codex_boundary.environment(private, argv)}
    temporary = None
    if codex_boundary.mode(argv) == "workspace-write":
        # Codex lets a session write its TMPDIR, and that counts before a denied directory above it.
        for left in Path(authoring).parent.glob("author-tmp-*"):  # by a call whose worker was killed
            shutil.rmtree(left, ignore_errors=True)
        temporary = Path(authoring).parent / ("author-tmp-" + uuid.uuid4().hex[:12])
        temporary.mkdir(mode=0o700)
        environment["TMPDIR"] = str(temporary)
    try:
        started = codex_boundary.launch(argv, paths["worktree"], [*private, *codex_boundary.withheld()],
                                        temporary=temporary, apart=_isolated(config))
        if _isolated(config) and codex_boundary.mode(argv) and codex_boundary.unwrapped(started) is started:
            # The pair's record says that its sessions are isolated, and this one is not: the sandbox program
            # that was found at the submission is not found now. Said, so that the record is not believed.
            _event(Path(config["job_dir"]), "authoring", "This author session is not started in a process space of "
                   "its own, though the pair's sessions are recorded as isolated: the sandbox program found at the "
                   "submission is not found now. It was told to leave other processes alone, as every session is.",
                   event_codes=["session_not_isolated"])
        return _author_process(config, deadline, authoring, log_path, paths, prompt, protected_inputs, started,
                               environment)
    finally:
        if temporary is not None:
            shutil.rmtree(temporary, ignore_errors=True)  # the session wrote there: nothing in it is followed


def _isolated(config):
    """Whether the job is one of a local pair whose sessions run in process spaces of their own
    (pair.ISOLATED in its pair record): its Codex author is then started in one
    (codex_boundary.launch)."""
    from . import pair
    return pair.here(config) and config[pair.KEY].get(pair.PROCESSES) == pair.ISOLATED


def _author_process(config, deadline, authoring, log_path, paths, prompt, protected_inputs, argv, environment):
    """One author process in its workspace, with ``argv`` and ``environment`` as _run_author made them.

    Its exit status is a TimeLimited when the call was stopped at nanolize's time limit: nanolize
    stopped it there, or its runner ended its own session for that time, at most reporting_time
    before it, and exited TIME_LIMITED (as runners.claude_author does to hand in its usage). The
    same status earlier is the runner's own, an ordinary failed call (a wrapper such as timeout
    that stopped it at a limit of its own)."""
    with log_path.open("ab", buffering=0) as log:
        limit = min(config["runner_timeout"], max(0.01, deadline - time.time()))
        stops = time.time() + limit
        process = subprocess.Popen(
            argv,
            cwd=paths["worktree"],
            # When this call is stopped (an epoch time): a runner that wraps a session of its own
            # can end it a little earlier and still hand in its usage, which a killed process cannot.
            env={**environment, RUNNER_DEADLINE: "%.3f" % stops},
            stdin=subprocess.PIPE,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        try:
            process.communicate(prompt.encode(), timeout=limit)
        except subprocess.TimeoutExpired:
            checks_api._kill_tree(process)
            process.wait()
            _guard(config)
            if rewrite.control_snapshot(authoring) != protected_inputs:
                raise CheckpointInvalid("Rewrite runner changed frozen contract, knowledge or feedback")
            return TimeLimited(TIME_LIMITED)
        except BaseException:
            checks_api._kill_tree(process)
            process.wait()
            raise
        finally:  # Codex records each --cd folder as trusted; drop this job's entry
            from . import codex_boundary  # a Codex author of an isolated pair is started by the sandbox program
            if Path(codex_boundary.unwrapped(argv)[0]).name == "codex":
                from .codex_trust import forget_job_trust
                forget_job_trust([authoring])
    if rewrite.control_snapshot(authoring) != protected_inputs:
        raise CheckpointInvalid("Rewrite runner changed frozen contract, knowledge or feedback")
    # History, references or remotes the runner added are a rejected attempt (see job_tools.authoring).
    if process.returncode == TIME_LIMITED and stops - time.time() <= reporting_time(limit):
        return TimeLimited(TIME_LIMITED)  # its runner ended the session for the time this call was given
    return process.returncode


def _runner_unavailable(config, offset, log_path=None):
    """What the runner said when it could not run, from the end of this call's output (``log_path``,
    the job's runner.log unless given, after ``offset``; its last mebibyte), or None. A runner that
    reports events says it in an error event or as the result of a failed session (_RUNNER_LIMIT);
    one that prints text says it last, in a line that begins as such a report does (_RUNNER_SAID).
    What an author wrote in the session is neither: an assistant's event is no error event, and a
    sentence about a rate limit does not begin like the runner's. The text is the provider's, so it
    is cleaned as everything is that goes into the owner's private record (_owner_text)."""
    try:
        with Path(log_path or Path(config["job_dir"]) / "runner.log").open("rb") as log:
            log.seek(max(offset, log.seek(0, os.SEEK_END) - (1 << 20)))
            lines = [line for line in log.read().decode("utf-8", errors="replace").splitlines() if line.strip()]
    except OSError:
        return None
    for position, line in enumerate(lines):
        try:
            event = json.loads(line)
        except ValueError:
            event = None
        if isinstance(event, dict):
            error = event.get("error") if isinstance(event.get("error"), dict) else {}
            failed = event.get("type") in ("error", "turn.failed") or (  # a type of any JSON type: no set
                event.get("type") == "result" and event.get("is_error") is True)
            said = " ".join(part for part in (event.get("message"), error.get("message"), error.get("type"),
                                              event.get("result")) if isinstance(part, str)) if failed else ""
            found = _RUNNER_LIMIT.search(said)
        else:
            said, found = line, position == len(lines) - 1 and _RUNNER_SAID.match(line.strip())
        if found:
            return _owner_text(config, said)
    return None


def _commit(root):
    # Explicit ignored exclusions can make `git add . :(exclude).nanolize` fail.
    # Enumerate eligible paths and use literal NUL-delimited pathspecs instead;
    # this includes tracked deletions and treats hostile filenames as data.
    excluded = {b".nanolize", b".lma", b"graphify-out", b".codegraph", b".ua", b".understand-anything", b".pytest_cache",
                b"__pycache__"}
    names = _git(root, "ls-files", "--cached", "--others", "--exclude-standard", "-z").stdout
    paths = sorted({name for name in names.split(b"\0")
                    if name and not any(part in excluded or is_private_state(os.fsdecode(part)) for part in name.split(b"/"))})
    if paths:
        # --force: a tracked file below an ignored directory (changed or deleted) is
        # otherwise refused with exit 1. The list never names untracked ignored files.
        _git(root, "--literal-pathspecs", "add", "--all", "--force", "--pathspec-from-file=-",
             "--pathspec-file-nul", input_data=b"\0".join(paths) + b"\0")
    staged = _git(root, "diff", "--cached", "--name-only", "-z").stdout.split(b"\0")
    if any(part in excluded or is_private_state(os.fsdecode(part))
           for name in staged if name for part in name.split(b"/")):
        raise ValueError(prompts.text("shared.rejection.private_files_staged"))
    if _git(root, "diff", "--cached", "--quiet", check=False).returncode:
        _git(
            root,
            "-c",
            "user.name=nanolize",
            "-c",
            "user.email=nanolize@localhost",
            "commit",
            "-m",
            "Apply reviewed nanolization scope",
        )


def _repair_mode(config):
    return "until_executed_checks_pass" if config.get("max_attempts", 1) is None else "bounded"


AUTHOR_USAGE = "author-usage.jsonl"  # in a job directory: what each author call reported it used
TIME_LIMITED = 124  # an author call's exit status when it was stopped at its time limit (runner_timeout or the work deadline)
_USAGE_EVENTS = {"turn.completed", "result"}  # the events in which a runner reports a finished call's usage
_USAGE_KEYS = ("input_tokens", "cached_input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens",
               "output_tokens", "reasoning_output_tokens")
_USAGE_LOCK = threading.Lock()


def _runner_usage(log_path, offset):
    """What an author call's own output says it used, from the JSON events it wrote after ``offset``
    (codex's turn.completed, Claude's result); None when the runner reported none. ``tokens`` is
    what the call was billed for reading and writing: input, output and cache tokens."""
    totals, found = dict.fromkeys(_USAGE_KEYS, 0), False
    try:
        with Path(log_path).open("rb") as log:
            log.seek(offset)
            for raw in log:
                if not raw.startswith(b"{"):
                    continue
                try:
                    event = json.loads(raw)
                except ValueError:
                    continue
                usage = event.get("usage") if (isinstance(event, dict) and isinstance(event.get("type"), str)
                                               and event["type"] in _USAGE_EVENTS) else None
                if isinstance(usage, dict):
                    for key in _USAGE_KEYS:
                        if type(usage.get(key)) is int and usage[key] >= 0:
                            totals[key] += usage[key]
                            found = True
    except OSError:
        return None
    if not found:
        return None
    tokens = sum(totals[key] for key in ("input_tokens", "output_tokens", "cache_read_input_tokens",
                                         "cache_creation_input_tokens"))
    return {"status": "reported", "tokens": tokens, **{key: value for key, value in totals.items() if value}}


def _record_usage(config, authoring, usage, seconds, exit_code=None):
    """Keep what one author call used with the job (AUTHOR_USAGE): one line for each call, with how
    long it ran (duration_seconds, the key of every timing a job records) and how it ended
    (exit_code 124: stopped at its time limit; None: interrupted)."""
    job_dir = Path(config["job_dir"])
    line = {"time": _now(), "workspace": "job" if Path(authoring) == job_dir / "authoring" else Path(authoring).parent.name,
            "duration_seconds": round(seconds, 3), "exit_code": exit_code,
            **(usage or {"status": "unavailable", "tokens": None})}
    with _USAGE_LOCK, (job_dir / AUTHOR_USAGE).open("a") as stream:
        stream.write(json.dumps(line, sort_keys=True) + "\n")


def author_usage(job_dir):
    """Every author call's recorded usage, oldest first."""
    try:
        lines = (Path(job_dir) / AUTHOR_USAGE).read_text().splitlines()
    except OSError:
        return []
    found = []
    for line in lines:
        try:
            found.append(json.loads(line))
        except ValueError:
            continue
    return found


def _tokens_used(config):
    """Tokens the job's authors and its controller reported so far; calls that reported none count nothing.

    The main job of a pair (nanolize.pair) counts what its draft job reported as well, its authors
    and its controller, whether the draft was imported or not: the owner's limit is on what the
    run's authors and controller use, and a draft that was written and then not taken was paid for
    all the same. A draft job holds controller rounds only in parallel mode, where it goes on to
    compare and repair (strategies.advice.planned); those rounds are the run's as its authors are.
    A draft job counts its own calls only. No session of the freeze (a test designer, a reviewer)
    reports here or is bounded by the limit, in any job: a draft that costs much must not be
    able to cut the main job's test design short."""
    from . import pair
    from .job_tools import read_journal

    def reported(directory):
        authors = sum(item["tokens"] for item in author_usage(directory) if type(item.get("tokens")) is int)
        rounds = sum(tokens for tokens in (
            (entry.get("result") or {}).get("tokens")  # a controller round's usage, as its decision line keeps it
            for entry in read_journal(directory) if entry.get("kind") == "decision") if type(tokens) is int)
        return authors + rounds
    used = reported(Path(config["job_dir"]))
    if pair.role(config) == "main":
        used += reported(pair.partner(config)["job_dir"])
    return used


def _tokens_left(config):
    """Whether the owner's token limit (``max_total_tokens``) leaves room for another author call; True without one."""
    limit = config.get("max_total_tokens")
    return limit is None or _tokens_used(config) < limit


def _attempt_available(config, attempt):
    limit = config.get("max_attempts", 1)
    path = Path(config.get("job_dir", ".")) / stages.STATE
    used = _read(path)["author_attempts"] if path.is_file() else attempt
    return limit is None or used < limit


def budget_wait(reason):
    """The stop of a job that ran out of time or of its owner's tokens (``reason``, one of
    repair_policy.BUDGET_STOPS) with nothing accepted to deliver: its checkpoint, candidates and
    evidence stay, and its owner adds to the budget or asks for what there is (resume)."""
    if reason == "token_limit_reached":
        return TokenBudgetExceeded("The owner's token limit is spent and no accepted candidate can be delivered")
    return JobBudgetExceeded("Too little job time remains for another author call and no accepted candidate can be delivered")


def _progress(config):
    path = Path(config.get("job_dir", ".")) / stages.STATE
    return _read(path) if path.is_file() else stages.initial_state()


def _repair_decision(config, plan, report, candidate_passed, installation, attempt, *, forced_stop=None,
                     progress=None, time_left=None, tokens_left=None):
    """Separate actionable behavior failures from missing or inconclusive evidence.

    Behavior repair stops (``stop_reason``, one of STOP_REASONS) when it stalls (see
    _track_repair_round), when no author attempt or no time for one remains, when the owner's
    limit on behavior and delivery repairs is reached (repair_limit_reached: the job's
    repair_attempts against repair_policy.behavior_repair_limit; a performance repair is counted
    apart and never stopped by it), when
    nothing is left to repair but checks the candidate left inconclusive, or when a
    strategy forces ``forced_stop`` (a controller's ``controller_stopped``). A stop calls no
    author again: an unaccepted candidate gives way to the saved accepted candidate, else
    to the best repair candidate unless that is this fully verified one; the restored
    candidate gets a fresh full verification and is then delivered.

    The job's saved progress and the clock are read unless ``progress`` and ``time_left``
    (whether a new author call still has time) are given: with both, the decision is a
    function of its arguments (strategies.advice passes the progress it derives from the ledger).
    ``tokens_left`` is the same for the owner's token limit (default: what the job's calls reported).

    A stop for time or tokens (BUDGET_STOPS) with nothing accepted to deliver carries
    ``wait_for_budget``: the job then waits for its owner instead of delivering what still fails.

    A job that holds its candidates to the original's performance (performance.enabled) reads the
    comparison folded into ``report`` as well, and the order of the chain below is its priority:
    behavior, then delivery, then performance, then size. A behavior-accepted candidate whose
    comparison failed gets a performance repair (reason retrying_performance), as long as the
    owner's limit on those repairs allows one. When it does not, that is no stop: the delivery
    carries the gap (reason performance_repair_limit_reached). The policy schedules no optimization
    itself; a controller's agent may call an author for one (phase task_optimization), and what
    follows such a call is decided here. Two more restores of the remembered candidate:
    after an optimization on which a benchmark does worse than on the remembered candidate (it
    fails where that one did not, or is slower still by more than its allowed difference:
    performance_evidence.worse), and after a performance repair that broke behavior (behavior is
    never given up for speed; the repair stays counted). The decision then carries ``performance``:
    the comparison's status, the ids of the failed benchmarks and, for such an optimization, the
    ones it made worse (``slowed``).

    Evidence that saw frozen inputs change (``unsafe``) is none, and no author can repair it. With a
    behavior-accepted candidate saved, repair stops there (``frozen_inputs_changed``) and that
    candidate is restored and verified again before delivery, as on any stop; a restored candidate
    whose own evidence is unsafe, and a job with nothing accepted, deliver nothing on it
    (``frozen_evidence_changed``).
    """
    derived, limit = progress is not None, config.get("max_attempts", 1)
    repairs = behavior_repair_limit(config)
    classified = classify_verification_failures(plan, report)
    unsafe = classified["unsafe"] or any(
        issue.get("code") in FROZEN_INPUT_ISSUES for issue in report.get("issues", [])
    )
    # An installation whose steps passed but those the owner excluded as unrunnable here (not_run) is a gap
    # and no failure: nothing is repaired for it (workflow.check_installation).
    delivery_failure = (not candidate_passed
                     or installation.get("status") not in INSTALLATION_NOT_FAILED
                     or any(issue.get("code") in UNSAFE_ISSUES - FROZEN_INPUT_ISSUES
                            for issue in report.get("issues", [])))
    other_failure = delivery_failure or not size_target_allows_delivery(report)
    policy = _repair_mode(config)
    progress = progress if derived else _progress(config)
    accepted = stages.checks_accepted(plan, report, candidate_passed, installation)
    from . import performance, performance_evidence
    measured = performance_evidence.verdict(config, report)  # None: the job does not judge performance
    slower = measured is not None and accepted and measured["status"] == "failed"
    remembered = progress.get("accepted") or {}
    # The benchmarks on which this candidate does worse than the remembered one, and whether the
    # owner's performance repairs are spent: the job then goes on to what comes next.
    slowed = (performance_evidence.worse(config, report, remembered)
              if slower and progress["phase"] == "task_optimization" else [])
    spent = slower and progress.get("performance_repair_attempts", 0) >= performance.settings(config)["max_repairs"]
    if slowed:
        measured = {**measured, "slowed": slowed}
    # An optimization that broke behavior returns to the saved behavior-accepted
    # candidate instead of repairing the regression it introduced. The restored
    # candidate is verified again before delivery. So does one on which a benchmark does worse
    # than on the saved candidate, and a performance repair that broke behavior.
    restore = bool(remembered) and (
        progress["phase"] == "task_optimization" and (not accepted or bool(slowed))
        or progress["phase"] == "performance_repair" and not accepted)
    action = ("restore" if restore else "behavior_repair" if classified["repairable"]
              else "delivery_repair" if policy == "bounded" and delivery_failure
              else "performance_repair" if slower and not other_failure and not spent else None)
    # Why a new author call cannot start; a restore calls no author.
    blocked = None if unsafe or action in {None, "restore"} else (
        "attempt_limit_reached" if not (limit is None or progress["author_attempts"] < limit if derived
                                             else _attempt_available(config, attempt))
        # The owner's limit on behavior and delivery repairs, which a performance repair is not counted against.
        else "repair_limit_reached" if (action in {"behavior_repair", "delivery_repair"} and repairs is not None
                                        and progress.get("repair_attempts", 0) >= repairs)
        else "token_limit_reached" if not (("job_dir" not in config or _tokens_left(config)) if tokens_left is None
                                           else tokens_left)
        else "time_exhausted" if not (_author_time_left(config) if time_left is None else time_left) else None)
    retry = action is not None and blocked is None and not unsafe
    inconclusive = any(gap["reason"] == "verification_timed_out" for gap in classified["unverified_checks"])
    reason = ("frozen_evidence_changed" if unsafe else "restoring_accepted_candidate" if retry and restore
              else "retrying_performance" if retry and action == "performance_repair"
              else "retrying_failed_checks" if retry and classified["repairable"]
              else "retrying_delivery_checks" if retry else blocked
              or ("nonbehavior_delivery_failure" if other_failure
                  else "performance_repair_limit_reached" if spent  # slower, no repair left and nothing else to try
                  else "inconclusive_checks" if inconclusive else "no_executed_failures"))
    best, restoring = progress.get("best"), progress["phase"] in {"restore", "restore_best"}
    if unsafe:
        # Nothing this evidence observed counts: the saved accepted candidate, unless it is the one restored
        # here, takes this one's place, as on a stop (before: the job delivered this one as failed, or failed).
        stop = (progress.get("stop_reason") or "frozen_inputs_changed"
                if progress.get("accepted") is not None and not restoring else None)
    else:
        # Only behavior repair stops; an accepted candidate's blocked performance repair is no stop.
        stop = progress.get("stop_reason") or forced_stop or (None if accepted else
            "repair_stalled" if best and progress.get("stalled_rounds", 0) >= STALL_ROUNDS
            else reason if reason in STOP_REASONS else None)
    if stop:
        # A stop restores at most once, so a restored candidate that fails again is delivered.
        action = (None if accepted or restoring
                  else "restore" if progress.get("accepted") is not None
                  else "restore_best" if best and (best["attempt"] != progress.get("verified_attempt")
                                                   or report.get("verification_scope") == "targeted")
                  else None)
        retry, reason = action is not None, stop
    # Out of time or of the owner's tokens with nothing accepted to deliver: the job waits for its
    # owner (budget_wait) instead of delivering what still fails. With an accepted candidate saved
    # the stop restores and delivers it as ever; so it does once the owner asked for what there is.
    waits = (stop in BUDGET_STOPS and not accepted and progress.get("accepted") is None
             and progress.get("stop_reason") is None and not config.get("deliver_at_budget"))
    return {**classified, "policy": policy, "attempt": attempt,
            "max_attempts": config.get("max_attempts", 1), "retry": retry,
            "reason": reason, "unsafe": unsafe, "next_action": action,
            "behavior_accepted": accepted, "stop_reason": stop, **({"wait_for_budget": stop} if waits else {}),
            **({"performance": measured} if measured is not None else {})}


def _installation_binding(config, attempt):
    worktree = Path(config["job_dir"]) / "worktree"
    return {
        "job_id": config["job_id"], "attempt": attempt,
        "candidate_tree_sha256": records.digest(_candidate_tree(worktree)),
        "checks_sha256": records.digest(config.get("installation_checks", [])),
        "python": config.get("installation_python"),
    }


def _baseline_unstable_checks(baseline):
    """Checks whose repeated baseline runs disagreed (flaky exit or unstable output)."""
    unstable, flaky = unstable_checks(baseline.get("checks", []), baseline.get("issues", []))
    return set(unstable) | set(flaky)


def _require_behavior_baseline(config, baseline, *, stable_output=False, named=None):
    """Require the frozen original checks this job relies on to have passed.

    At freeze, ``stable_output`` also requires one output contract whose repeated
    baseline runs agreed: flaky or unstable checks are gaps, never an oracle, so
    without one no candidate could be accepted and the job stops before authoring.
    An output that differs with the tree the original runs in is none either
    (repair_policy.TREE_DEPENDENT): every candidate runs in another tree.
    A baseline is never recaptured, so these refusals are final. ``named`` (a check's
    name -> its alias) names the checks for a reader who sees aliases only.
    """
    def listed(names):
        return ", ".join(sorted(names) if named is None else (named[name] for name in sorted(names)))

    def refused(message, kind, concerns=None):
        error = BaselineUnusable(message)
        error.kind, error.concerns = kind, concerns
        return error
    readiness = _read(Path(config["job_dir"]) / "execution-readiness.json")
    coverage = readiness.get("coverage", {})
    names = coverage.get("usable_checks", [])
    outputs = coverage.get("output_contract_checks") or []
    if readiness.get("status") != "ready" or not names or not outputs:
        raise refused("Strict execution has no frozen usable behavior contract", "no_behavior_contract")
    # A check that was counted for its case report (execution_readiness: its command says that it reports
    # its cases) is a behavior contract only when its run on the original left such a report with a case that
    # passed. One whose report never appeared, or holds no passed case, is an exit status and no contract.
    ran = {check["name"]: check for check in baseline.get("checks", [])}
    silent = sorted(name for name in coverage.get("case_report_checks") or ()
                    if not (ran.get(name, {}).get("case_evidence") == "available"
                            and (ran[name].get("cases") or {}).get("passed")))
    outputs = [name for name in outputs if name not in silent]
    if not outputs:
        # Where a report was lost with the end of the run's output, the refusal says so and names the bound: the
        # check ran and passed, and nothing else tells its owner why it counts for nothing.
        from . import case_reports
        lost = [name for name in silent if case_reports.cut(ran.get(name, {}).get("case_evidence_reason"))]
        raise refused("No behavior contract remains: the checks that were counted for their case report left none "
                      "with a passed case on the original (" + listed(silent) + "), and an exit status alone is no "
                      "behavior fingerprint" + ("".join(". Of " + listed([name]) + ": " + case_reports.cut_said()
                                                        for name in lost)), "no_behavior_contract", len(silent))
    observed = {check["name"]: check.get("status") for check in baseline.get("checks", [])}
    failed = sorted(name for name in names if observed.get(name) != "passed")
    # A check the original itself fails is no criterion (repair_policy.NOT_CRITERIA): it is listed
    # apart and the job goes on with the others. With none left there is nothing to accept on. A
    # check that gave no verdict on the original (it could not be launched, it ran out of time) is
    # missing evidence, as it always was: the job does not start on a baseline with such holes,
    # unless its owner excluded the check because it cannot be executed here, or the check declares
    # GPUs and its batch got none (check_executor.NO_GPU): that check did not run, the job said so
    # when it happened, and it goes on with the checks that ran. Such a check stays missing
    # evidence for whatever reads the baseline after this (a gap, original_baseline_not_passed).
    from .check_executor import EXCLUDED, NO_GPU
    from .repair_policy import observed_failure, tree_dependent_checks
    results = {check["name"]: check for check in baseline.get("checks", [])}
    unobserved = [name for name in failed if not observed_failure(results.get(name) or {})
                  and (results.get(name) or {}).get("reason") not in (EXCLUDED, NO_GPU)]
    if failed and (len(failed) == len(names) or unobserved):
        raise refused("Behavior baseline did not pass its retained checks: " + listed(unobserved or failed),
                      "retained_checks_not_passed", len(unobserved or failed))
    if stable_output:
        placed = tree_dependent_checks(baseline.get("checks", []), baseline.get("issues", []))
        unstable = _baseline_unstable_checks(baseline) | placed | set(failed)
        if all(name in unstable for name in outputs):
            raise refused("No stable output comparison remains: the original output checks "
                          + ("did not pass or " if set(failed) & set(outputs) else "")
                          + "differed between repeated baseline runs"
                          + (" or with the tree they ran in" if placed & set(outputs) else "")
                          + " (" + listed(outputs) + ")", "no_stable_output_comparison", len(outputs))


def _installation_summary(installation):
    results = installation.get("results", [])
    return {
        "status": installation.get("status", "not_configured"),
        "checks_passed": sum(check.get("status") == "passed" for check in results),
        "checks_total": len(results),
        "environment_metadata_complete": installation.get("environment_metadata_complete") is True,
    }


def _load_installation(config, attempt):
    path = Path(config["job_dir"]) / "attempts" / str(attempt) / "installation.json"
    if not path.is_file():
        raise ValueError("Installation evidence is missing from this candidate checkpoint")
    installation = _read(path)
    if installation.get("execution_binding") != _installation_binding(config, attempt):
        raise ValueError("Installation evidence belongs to a different candidate, attempt or owner configuration")
    if config.get("installation_checks"):
        current = workflow._identity(_job_worktree(config))
        if installation.get("operation") != "installation_check" or any(
            installation.get(key) != current[key]
            for key in ("repository_id", "candidate_source_sha256", "candidate_contract_sha256", "git_head")
        ):
            raise ValueError("Installation evidence is missing the current candidate binding")
        if installation.get("checks") != config["installation_checks"]:
            raise ValueError("Installation evidence does not match the owner-authorized checks")
        # not_run: every step passed but those the owner excluded as unrunnable here (workflow.check_installation).
        from .check_executor import EXCLUDED
        if installation.get("status") not in {"passed", "failed", "not_run"} or installation["status"] == "not_run" and (
                not any(row.get("reason") == EXCLUDED for row in installation.get("results", []))):
            raise ValueError("Configured installation evidence has an invalid status")
    elif installation.get("status") != "not_configured":
        raise ValueError("Installation was not configured by the owner")
    return installation


def installation_without_python(checks):
    """The programs a job's installation steps start, in their order and each once (``npm``,
    ``node``), where there are steps and none starts {python}; else None. For such a list
    workflow.check_installation makes no Python environment, and what a job says of its
    installation is worded by this: the event (installing_message), the controller's guide
    (strategies.controller) and the tool's summary for the job (job_tools.catalog). A list with a
    Python step, and a job without steps, read what they always read."""
    starts = [check["argv"][0] for check in checks or ()
              if isinstance(check, dict) and isinstance(check.get("argv"), list) and check["argv"]
              and isinstance(check["argv"][0], str)]
    if not starts or "{python}" in starts:
        return None
    return list(dict.fromkeys(word.strip("{}") for word in starts))


def installing_message(checks):
    """What the event of a candidate's installation says, by its steps (workflow.check_installation): a
    list with a step that starts {python} makes a fresh Python environment, as it always did; one of
    {node} and {npm} steps alone makes none, and its steps install into an empty directory."""
    programs = installation_without_python(checks)
    if programs is None:
        return "Building and checking this candidate in a fresh isolated Python environment."
    return ("Building and checking this candidate with the owner's installation steps (" + " and ".join(programs)
            + ") in a fresh empty directory: no Python environment is made.")


def _installation_phase(config, attempt):
    directory = Path(config["job_dir"])
    worktree = _job_worktree(config)
    binding = _installation_binding(config, attempt)
    checks = config.get("installation_checks", [])
    if checks:
        _event(directory, "installing", installing_message(checks), attempt=attempt)
        # With the directories the job's manifest declares for its checks, where a step names none itself, and
        # with the job's plan: the candidate's inventory is complete as its comparison judges it, where what
        # the original could not read or parse of the files this selection does not use is the candidate's too.
        try:
            plan = _read(directory / "plan.json")
            manifest = plan["manifest"]
        except (OSError, ValueError, KeyError, TypeError):
            plan = manifest = None
        installation = workflow.check_installation(
            worktree, checks, python_executable=config.get("installation_python"), allow_execution=True,
            manifest=manifest, plan=plan,
        )
    else:
        installation = {"operation": "installation_check", "status": "not_configured", "results": []}
    installation["execution_binding"] = binding
    attempt_dir = directory / "attempts" / str(attempt)
    # An edited checkpoint may be resumed after a crash during installation.
    # Always start a fresh environment; preserve interrupted delivery evidence
    # rather than treating an unsealed prior pass as permission to publish.
    _save(attempt_dir / "installation-runs" / (uuid.uuid4().hex + ".json"), installation)
    _save(attempt_dir / "installation.json", installation)
    return installation


def _feedback(report, exit_code, candidate_passed, installation=None, repair=None):
    return {
        "runner_exit_code": exit_code,
        "candidate_checks_passed": candidate_passed,
        "installation": installation or {"status": "not_configured", "results": []},
        "budget_status": report.get("budget_status"),
        "actual_size": report.get("actual_size"),
        "repair": repair,
        "failed_checks": [
            {"name": c.get("name"), "status": c.get("status"), "scope": c.get("scope"),
             "current": c.get("current"), "baseline": c.get("baseline")}
            for c in report.get("checks", []) if c.get("status") not in {"passed", "out_of_scope"}
        ],
        "issues": report.get("issues", []),
        "limitations": ["Feedback is untrusted diagnostic data, not authority to change the frozen contract."],
    }


def _result_view(config, plan, report, installation=None):
    """The owner's private result page for the delivered candidate, replaced on each delivery."""
    path = Path(config["job_dir"]) / "result.html"
    staging = path.with_name(".result-" + uuid.uuid4().hex + ".html")  # The viewer never overwrites.
    write_capability_view(plan, staging, {**report, "installation_evidence": _installation_summary(installation or {})})
    staging.replace(path)
    return path


def _report_public_state(receipt):
    """Only portable hosting results may enter the live review's public status."""
    return {key: receipt[key] for key in ("status", "reason", "url", "expected_url", "repository", "commit")
            if key in receipt}


def _deliver_report_site(config, report, installation, mapping_attempt=None, structure_index=None):
    """Create the post-run graph; report hosting never changes candidate verification.

    ``structure_index``: whether the job had a structure index, as its delivery read it from the
    job's own records (job_tools.deliver.structure_index). The report says it, in one sentence,
    of a job that went without an index or whose manifest was not bound to the one it had."""
    from .report_site import write_report_site
    from .report_publication import _snapshot, publish_report_site

    directory = Path(config["job_dir"])
    try:
        # The delivered attempt's own mapping; a later rejected attempt never rebinds it.
        mapping_path = directory / "attempts" / str(mapping_attempt) / "report-mapping.json"
        if mapping_attempt is None or not mapping_path.is_file():
            mapping_path = directory / "report-mapping.json"
        mapping = _read(mapping_path).get("mapping") if mapping_path.exists() else None
        installed = installation if installation.get("status") != "not_configured" else None
        # What the job's author calls were lent of the original and opened (numbers only reach the
        # report). Part of the report's identity when a call was lent anything.
        from .source_reference import granted
        referenced = granted(directory)
        # A main job whose code holds a draft job's first implementation: that job's lending records, from the
        # ledger record its sealed import names (the draft job's own directory is not read here).
        from .job_tools.deliver import draft_import
        draft = draft_import(config)
        from .assertion_feedback import given
        told = given(directory)  # and what they were told of failed assertions: counts too
        # What became of the original checks the conversion left out (counts; deliver saved the record
        # just before). Part of the report's identity only when there is a record.
        from . import original_checks
        left_path = directory / original_checks.FILE
        left = original_checks.view(_read(left_path)) if left_path.is_file() else None
        # The replay of those checks' tests on the delivered code, when deliver made one: counts.
        from . import original_replay
        replay_path = directory / original_replay.FILE
        replayed = original_replay.view(_read(replay_path)) if left and replay_path.is_file() else None
        if left and replayed:
            left = {**left, "replay": replayed}
        # Part of the report's identity only where the job knows: a job that does not (an unbound manifest
        # and no record of a scope check, as when its review asked for none) gets the report it always got.
        indexed = (structure_index if isinstance(structure_index, dict)
                   and structure_index.get("state") in ("bound", "unbound", "none") else None)
        identity = records.digest({"verification": report, "installation": installed, "mapping": mapping,
                                   **({"source_reference": referenced} if referenced else {}),
                                   **({"draft_import": draft} if draft else {}),
                                   **({"assertion_values": told} if told else {}),
                                   **({"original_checks": left} if left else {}),
                                   **({"structure_index": indexed} if indexed else {})})
        site = directory / ("report-site-" + identity[:24])
        if site.exists():
            previous = _read(directory / "report-site.json")
            if (previous.get("evidence_sha256") != identity or previous.get("site_dir") != str(site)
                    or previous.get("manifest_sha256") != _sha256(site / "nanolize-report-site.json")):
                raise ValueError("Saved report site no longer matches this candidate's evidence")
            manifest, _ = _snapshot(site)
            receipt = {"status": "generated", "report_id": manifest["report_id"],
                       "site_dir": str(site), "index_path": str(site / "index.html")}
        else:
            # What the delivery's size is without comments and docstrings (deliver wrote it just before): numbers.
            quality = _read(directory / "code-quality.json") if (directory / "code-quality.json").is_file() else None
            receipt = write_report_site(_job_worktree(config), report, site, installation=installed, mapping=mapping,
                                        source_reference=referenced, quality=quality, left_out=left,
                                        assertion_values=told, draft=draft, structure_index=indexed)
        _save(directory / "report-site.json", {**receipt, "evidence_sha256": identity,
                                               "manifest_sha256": _sha256(site / "nanolize-report-site.json")})
        result = {"status": "generated", "report_id": receipt["report_id"],
                  "publication_status": "not_requested"}
    except (ValueError, OSError, RuntimeError) as error:
        if isinstance(error, WORKER_STOPS):
            raise  # the worker's own stop (its watchdog's, a hold) raised while the report was made: no failure of it
        _save(directory / "report-site-error.json", {"error": str(error)})
        return {"status": "failed", "publication_status": "not_attempted",
                "message": "Report generation failed; private report diagnostics are available."}
    if not config.get("report_repository"):
        return result
    try:
        _guard(config)
    except JobBudgetExceeded:
        result.update(publication_status="not_attempted",
                      message="The run deadline elapsed before report hosting; the local report is retained.")
        return result
    _event(directory, "publishing", "Publishing this run's public-safe functional graph report.")
    try:
        published = publish_report_site(site, config["report_repository"],
            branch=config.get("report_branch", "gh-pages"), allow_publication=True)
        _save(directory / "report-publication.json", published)
        result.update(publication_status=published["status"], publication=_report_public_state(published))
    except (ValueError, OSError, RuntimeError) as error:
        if isinstance(error, WORKER_STOPS):
            raise  # as above, while it was published
        _save(directory / "report-publication-error.json", {"error": str(error)})
        result.update(publication_status="failed",
                      message="Public hosting failed; the generated local graph report is retained.")
    return result


def _refresh_report_publication(directory, record):
    site = record.get("result", {}).get("report_site", {})
    if site.get("publication_status") != "pending":
        return record
    checked = directory / "report-publication-checked.json"
    if checked.exists() and time.time() - checked.stat().st_mtime < 10:
        return record
    from .report_publication import report_publication_status
    _save(checked, {"checked_at": _now()})
    try:
        receipt = report_publication_status(_read(directory / "report-publication.json"))
    except (ValueError, OSError, RuntimeError):
        return record  # Transient hosting failure can be checked again; never relabel it passed.
    _save(directory / "report-publication.json", receipt)

    def refresh(current):
        current_site = current.get("result", {}).get("report_site")
        if not isinstance(current_site, dict) or current_site.get("publication_status") != "pending":
            return None
        current_site.update(publication_status=receipt["status"], publication=_report_public_state(receipt))
        return current

    try:
        return _update_public(directory, refresh, timeout=RECORD_LOCK_TIMEOUT)
    except TimeoutError:
        return record  # The saved receipt is merged on a later status read.


def _delivery_failed(report, candidate_passed, installation, repair):
    # Retained source/API regressions may be repaired in this isolated
    # candidate; mutation of original oracles/evidence stops the job.
    # Checks fail delivery as the repair policy classifies them (a timeout or flaky original is a gap).
    return (not candidate_passed or bool(repair["failed_checks"]) or repair["unsafe"]
            or any(issue.get("code") in UNSAFE_ISSUES for issue in report.get("issues", []))
            or not size_target_allows_delivery(report)
            or installation.get("status") not in INSTALLATION_NOT_FAILED)


def _undone_optimization(progress, repair, attempt):
    """Keep in ``progress`` that the optimization of ``attempt`` gave way to the remembered
    candidate (the decision ``repair`` restores it), and why, for the feedback of the next
    optimization: it broke behavior (the failed checks), or it kept the behavior and left a
    benchmark failing that the remembered candidate passed (the benchmarks' ids)."""
    measured = repair.get("performance") or {}
    slowed = repair["behavior_accepted"] and measured.get("status") == "failed"
    names = list(measured.get("slowed") or measured.get("failed") or []) if slowed else []  # what it made worse
    progress.setdefault("failed_optimizations", []).append({
        "attempt": attempt, "phase": "task_optimization",
        "reason": "performance_not_preserved" if slowed else "behavior_not_accepted",
        "failed_checks": [check["id"] for check in repair["failed_checks"]],
        **({"failed_benchmarks": names} if slowed else {})})
    progress["reverted_failures"] = repair["failed_checks"]
    if "performance" in repair:  # only a job that judges performance keeps the key
        progress["reverted_performance"] = names


def _schedule_next(progress, repair, plan, attempt):
    """Point progress at the author or restore step a repair decision chose."""
    action = repair["next_action"]
    if action == "restore" and progress["phase"] == "task_optimization":
        _undone_optimization(progress, repair, attempt)
    progress["phase"] = action
    progress["screen_checks"] = repair_check_names(plan, repair) if action == "behavior_repair" else None
    return progress


_CONTROL_CHARACTER = re.compile(r"[\x00-\x1f\x7f]")
_ABSOLUTE_PATH = re.compile(r"(?<![\w.~<>-])(?:[A-Za-z]:[\\/]|~[\\/]|/)[^\s'\"<>|,;:()\[\]{}]+")


def _unresolved_failures(plan, report):
    """Failing items of the retained checks that failed, regressed or timed out in ``report``.

    Each failing test is one item: with JUnit case reports on both sides, each originally
    passing case that no longer passes; otherwise each failing test the output names (see
    repair_policy.failing_tests: pytest's lines, and unittest's list of failures), limited to the
    check's declared test files when it declares them. ``count`` is at least the number of originally passing tests that no
    longer pass, so a candidate whose checks crash before naming any test never looks
    better than one with a few failing tests. A check whose output the candidate cut off at
    the output limit, or left inconclusive by timing out, where the original passed, counts
    every originally passing test; other gaps (deferred, not run, flaky or failing
    originals) stay out. Verifier-side only: the count decides when repair stalls and the
    details reach only the owner's private record, never an author.
    """
    declarations = plan.get("manifest", {}).get("checks", [])
    records = {check.get("name"): check for check in report.get("checks", []) if isinstance(check, dict)}
    classified = classify_verification_failures(plan, report)
    timed_out = [gap for gap in classified["unverified_checks"] if gap["reason"] == "verification_timed_out"]
    failures = []
    for failed in classified["failed_checks"] + timed_out:
        declaration = declarations[int(failed["id"].rsplit("-", 1)[1]) - 1]
        record = records.get(declaration.get("name")) or {}
        current = record.get("current") if isinstance(record.get("current"), dict) else {}
        original = record.get("baseline") if isinstance(record.get("baseline"), dict) else {}
        kind = failed.get("failure_kind")  # None: timed out, inconclusive
        problem = ("output differs from the original" if kind == "output_mismatch"
                   else "timed out after " + str(current.get("timeout_seconds", declaration.get("timeout", 30)))
                   + " s (the original took "
                   + str(original.get("duration_seconds")) + " s)" if kind in {None, "timed_out_beyond_baseline"}
                   else "output exceeded the limit the original stayed within" if kind == "output_limit_exceeded"
                   else "exit status " + str(current.get("exit_code")) + " (original "
                   + str(original.get("exit_code")) + ")")
        now = current.get("case_status")
        if kind in {None, "output_limit_exceeded"}:  # no originally passing test is known to pass
            cases = original.get("case_status")
            tests, lost = [], (sum(value == "passed" for value in cases.values()) if isinstance(cases, dict)
                               else passed_tests(original) or 0)
        elif isinstance(original.get("case_status"), dict) and isinstance(now, dict):  # else the output decides
            tests = [{"id": case, "problem": now.get(case, "absent")} for case, value in original["case_status"].items()
                     if value == "passed" and now.get(case) != "passed"]
            lost = len(tests)
        else:
            files = {node.split("::", 1)[0] for node in declaration.get("test_nodes", []) if isinstance(node, str)}
            tests = [{"id": node, "problem": reason} for node, reason in failing_tests(current, files).items()
                     if not files or node.split("::", 1)[0] in files]
            before, after = passed_tests(original), passed_tests(current)
            if after is None and not current.get("output_truncated"):
                after = 0  # no summary: the run stopped before reporting any test
            lost = before - after if before is not None and after is not None else 0
            if lost > len(tests):
                problem += "; " + str(after) + " of " + str(before) + " originally passing tests pass"
        failures.append({"check": declaration.get("name"), "capabilities": list(failed["capabilities"]),
                         "tests": tests, "problem": None if tests and lost <= len(tests) else problem,
                         "count": max(len(tests), lost, 1)})
    # A defect the candidate introduced (such as import shadowing) is one item too.
    failures.extend({"check": None, "capabilities": [], "tests": [], "count": 1,
                     "problem": defect["code"].replace("_", " ") + ": " + ", ".join(defect["paths"])}
                    for defect in classified["candidate_defects"])
    return failures


def _failure_count(failures):
    return sum(failure.get("count") or len(failure["tests"]) or 1 for failure in failures)


def _unresolved_phrase(failures):
    """'12 tests in 2 checks', '1 check without test names', '1 candidate defect', joined; a check is never a test."""
    def counted(number, noun):
        return str(number) + " " + noun + ("" if number == 1 else "s")
    named = [failure for failure in failures if failure["tests"]]
    nameless = sum(failure["check"] is not None and not failure["tests"] for failure in failures)
    defects = sum(failure["check"] is None for failure in failures)
    parts = ([counted(sum(failure.get("count") or len(failure["tests"]) for failure in named), "test") + " in "
              + counted(len(named), "check")]
             if named else []) + ([counted(nameless, "check") + " without test names"] if nameless else []) + (
             [counted(defects, "candidate defect")] if defects else [])
    return " and ".join(parts) + (" still fails" if _failure_count(failures) == 1 else " still fail")


def _hide_private(config, text):
    """``text`` with the job directory and the original checkout named ``<private>``."""
    for private in sorted({str(Path(config["job_dir"])), str(Path(config["root"]))}, key=len, reverse=True):
        text = text.replace(private, "<private>")
    return text


def _owner_text(config, value, *, paths=True, limit=MAX_PROBLEM_LENGTH):
    """One line of at most ``limit`` characters (MAX_PROBLEM_LENGTH unless given; None: not cut)
    for the owner's private record, or for a record that is checked the same way (a reviewer's
    report).

    Terminal escapes and control characters are removed, the job and original
    checkout paths become ``<private>`` and, unless ``paths`` is false (node ids),
    any other absolute path becomes ``<path>``.
    """
    if not isinstance(value, str):
        return None
    text = _CONTROL_CHARACTER.sub(" ", _hide_private(config, ANSI_SEQUENCE.sub("", value)))
    if paths:
        text = _ABSOLUTE_PATH.sub("<path>", text)
    return " ".join(text.split())[:limit] or None


def _unresolved_record(config, failures, attempt, stop_reason):
    """The owner's private list of what the delivered candidate still fails, bounded and scrubbed."""
    listed, remaining, truncated = [], MAX_UNRESOLVED_TESTS, False
    for failure in failures:
        tests = failure["tests"][:remaining]
        truncated = truncated or len(tests) < len(failure["tests"])
        remaining -= len(tests)
        listed.append({"check": failure["check"], "capabilities": failure["capabilities"],
                       "tests": [{"id": _owner_text(config, test["id"], paths=False),
                                  "problem": _owner_text(config, test["problem"])} for test in tests],
                       "problem": _owner_text(config, failure["problem"]), "count": failure.get("count")})
    return {"schema_version": 1, "attempt": attempt, "stop_reason": stop_reason,
            "total": _failure_count(failures), "truncated": truncated, "failures": listed}


def _keep_candidate(config, checkpoint, tree, attempt_dir, step):
    """After checks ran: remove only the untracked files they added (noted privately); any other
    change to the committed candidate refuses verification, which a resume would only repeat."""
    worktree = Path(config["job_dir"]) / "worktree"
    after = _candidate_tree(worktree)
    added = set(after["files"]) - set(tree["files"])
    if added and {**after, "files": {key: value for key, value in after["files"].items() if key not in added}} == tree:
        _rewind_worktree(config, checkpoint)
        path, key = attempt_dir / "warnings.json", "untracked_files_removed_after_" + step.replace(" ", "_")
        warnings = _read(path) if path.is_file() else {}
        _save(path, {**warnings, key: warnings.get(key, 0) + len(added)})
    if _candidate_tree(worktree) != tree:
        raise CandidateChangedByChecks(step.capitalize() + " changed source, tests, dependencies, resources or HEAD;"
                                       " verification refused")


def _save_best(job_dir, attempt, report):
    """Keep this candidate's generated files as the best repair candidate (see stages.snapshot)."""
    return {**stages.snapshot(job_dir, "best", attempt), "candidate_git_head": report.get("candidate_git_head")}


def _best_artifacts(directory, progress):
    """The best repair snapshot's bytes, sealed by every later checkpoint."""
    saved = progress.get("best")
    return [directory / "best" / str(saved["attempt"]) / name for name in saved["files"]] if saved else []


def _screened_checks(report):
    """The names of the checks a targeted comparison ran (its screen), or None for a full comparison.
    A comparison records each retained check it left out as deferred (capability_verification)."""
    if report.get("verification_scope") != "targeted":
        return None
    return {check.get("name") for check in report.get("checks", []) if isinstance(check, dict)
            and (check.get("current") or {}).get("reason") != "deferred_repair_check"}


def _round_progress(progress, failures, scope):
    """Record one repair round's failing items (see _unresolved_failures); True when it becomes the new best.

    ``scope`` is None for a fully verified round, else the names of the checks a targeted screen
    ran (_screened_checks). A full round with fewer items than the best so far becomes the best
    and resets the stall count. A screen leaves checks unrun, so its count is only a lower bound:
    it resets the stall count when it is lower than every count so far, but never becomes the
    best. Otherwise ``stalled_rounds`` grows.

    One screen that this rule takes for progress is a stalled round all the same: a narrower
    comparison that repaired nothing. A screen of fewer checks counts fewer items whatever was
    repaired, so ``check_failures`` keeps what was last observed of each check: the failing
    items by check (a candidate's defects, which every comparison observes, under "") of the
    newest full round, brought up to date by every later screen for the checks it ran. While
    that record is there, a screen in which no check counts fewer items than the record holds
    for it has shown no repair and does not reset the stall count. Nothing else differs from
    the rule above: the counts, the best and the lowest screen are what they are without the
    record. The record is about one line of candidates, each repaired from the one before and
    compared once; a caller that cannot say so of the round takes the key out before it
    (strategies.advice.replay), and a screen without a record is counted by the rule above alone.
    """
    observed = {}
    for failure in failures:
        name = failure["check"] or ""
        observed[name] = observed.get(name, 0) + _failure_count([failure])
    count, record = sum(observed.values()), progress.get("check_failures")
    repaired = True
    if scope is None:
        progress["check_failures"] = observed
    elif record is not None:
        repaired = any(observed.get(name, 0) < items for name, items in record.items() if not name or name in scope)
        progress["check_failures"] = {**{name: items for name, items in record.items() if name and name not in scope},
                                      **observed}
    best, screen = progress.get("best_failures"), progress.get("best_screen")
    if scope is not None:
        if all(value is None or count < value for value in (best, screen)):
            progress["best_screen"] = count
            if repaired:
                progress["stalled_rounds"] = 0
                return False
    elif best is None or count < best:
        progress.update(best_failures=count, best_screen=None, stalled_rounds=0)
        return True
    progress["stalled_rounds"] = progress.get("stalled_rounds", 0) + 1
    return False


def _track_repair_round(config, plan, report, progress, attempt):
    """Measure a behavior-repair round and save a new best; at STALL_ROUNDS rounds without
    progress, repair stops with reason ``repair_stalled`` (see _repair_decision)."""
    if _round_progress(progress, _unresolved_failures(plan, report), _screened_checks(report)):
        progress.update(best=_save_best(Path(config["job_dir"]), attempt, report), best_attempt=attempt)


# What the owner reads when repair stops (see _repair_decision).
_STOP_TEXT = {"repair_stalled": "Repair stopped after " + str(STALL_ROUNDS) + " rounds without fewer failing tests",
              "attempt_limit_reached": "Repair stopped at the owner's author-attempt limit",
              "repair_limit_reached": "Repair stopped at the owner's limit on behavior repairs",
              "time_exhausted": "Repair stopped because too little job time remained for another author call",
              "token_limit_reached": "Repair stopped at the owner's token limit",
              "inconclusive_checks": "Repair stopped with checks the candidate left inconclusive",
              "controller_stopped": "Repair stopped on the controller's advice",
              "frozen_inputs_changed": "Repair stopped because a candidate's checks changed frozen inputs, so nothing "
                                       "they observed is evidence"}


def _record_stop(job_dir, progress, repair, attempt):
    """Save a newly decided repair stop in ``progress`` and announce it; returns whether it did."""
    stop = repair["stop_reason"]
    if stop is None or progress.get("stop_reason") is not None:
        return False
    progress["stop_reason"] = stop
    action = repair["next_action"]
    _event(job_dir, "repair_stopped", _STOP_TEXT[stop] + "; " + (
        "the saved behavior-accepted candidate" if action == "restore" else
        "the candidate with the fewest failures (attempt " + str(progress.get("best_attempt")) + ")"
        if action == "restore_best" else "the last verified candidate") + " is delivered"
        + (" after a fresh full verification." if action else "."),
        attempt=attempt, event_codes=[stop], failed_checks=[check["id"] for check in repair["failed_checks"]],
        failed_capabilities=repair["failed_capabilities"], unverified_checks=len(repair["unverified_checks"]))
    return True


def _verified_evidence(config, attempt):
    """A verified attempt's immutable evidence, sealed by every later checkpoint."""
    directory = Path(config["job_dir"]) / "attempts" / str(attempt)
    return (_read_comparison(directory / "verification.json"), _load_installation(config, attempt),
            _read(directory / "runner.json")["exit_code"],
            _read(directory / "candidate-checks.json")["all_passed"])


def _draft_files(authoring):
    """Generated authoring files around an author call; None when they cannot be read."""
    try:
        return stages.generated_files(authoring)
    except (OSError, ValueError):
        return None


def _rejection(config, error):
    """Diagnostics for rejected author output, as an author may read them; private paths are removed.

    rewrite.integrate raises GeneratedOutputRejected, whose ``reasons`` map each
    category to the offending generated paths (the author's own names), and its
    NoImplementationFiles subclass when nothing deliverable was produced. The
    categories and the message reach the author whole. Any other ValueError from
    integration or _commit is still a rejected attempt, carrying only its message.
    """
    reason = ("no_implementation_files" if isinstance(error, rewrite.NoImplementationFiles)
              else "integration_rejected")
    rejection = {"reason": reason, "message": _hide_private(config, str(error))}
    if isinstance(error, rewrite.GeneratedOutputRejected):
        rejection["categories"] = {category: [_hide_private(config, path) for path in paths]
                                   for category, paths in sorted(error.reasons.items())}
    return rejection


_REJECTION_CODE = re.compile(r"[a-z][a-z0-9_]{0,63}\Z")


def _rejection_codes(rejection):
    """Public enum codes of a rejection: its reason, then its categories; never paths."""
    return [rejection["reason"]] + [name for name in rejection.get("categories", {})
                                    if _REJECTION_CODE.fullmatch(name)]


def _repository_rejection(problem):
    """A rejected attempt for history, references, remotes or links in the author's repository."""
    return {"reason": "authoring_repository_changed",
            "message": prompts.render("author.feedback.repository_rejection", problem=problem)}


def _unreviewed_designs(rejected):
    """What the event of a test design says of the files it did not accept because of their review:
    how many a reviewer refused and how many no reviewer judged (their review was stopped at its
    limit, failed or returned no verdict for every file). Nothing when the review cost none: a
    count of rejections alone read as so many refusals, when in one job 13 of "20 proposals
    rejected" had never been read by a reviewer."""
    vetoed = sum((item.get("reasons") or [None])[0] == "reviewer_veto" for item in rejected)
    unread = sum((item.get("reasons") or [None])[0] == "not_reviewed" for item in rejected)
    if not unread:
        return ""
    return (f" Of the {len(rejected)} files not accepted, a reviewer refused {vetoed} and {unread} were not reviewed: "
            "their review ended without a verdict for them.")


def _lost_designs(failures):
    """What the event of a test design says of the attempts that gave nothing to review, by how they
    ended; nothing when there was none. Without it a design in which every designer's call was
    refused reads as one in which no leaf needed a test."""
    lost = {}
    for item in failures:
        # A session with drafts left files that a finishing session took over. One that only corrected
        # vetoed files of a leaf (``revision``) is none of these attempts: the leaf has its valid test, and
        # the file that stayed uncorrected is counted among the unrevised ones (_unrevised_designs). Nor is the
        # record of a leaf that no round asks again for what the place of the checks lacks: no session ran
        # for it, and an event of its own says what is missing (_design_lacks).
        if not item.get("drafts") and not item.get("revision") and item["status"] != "environment_missing":
            lost[item["status"]] = lost.get(item["status"], 0) + 1
    if not lost:
        return ""
    return (f" {sum(lost.values())} design attempts gave nothing to review ("
            + ", ".join(f"{status}: {count}" for status, count in sorted(lost.items()))
            + "); a leaf whose attempts all ended so has no designed test.")


def _unrevised_designs(unrevised, accepted):
    """What the event of a test design says of the refused test and scenario files that no designer
    was asked to correct (design_tests' ``unrevised``; a refused performance file is said with the
    performance files), and of the scenario functions taken out of accepted files (pinned ones too);
    nothing without either. A count of rejections does not say that what these files checked is checked by nothing."""
    files = [item for item in unrevised if not item.get("performance")]
    cut = sum(len(test.get("cut", ())) for test in accepted)
    return ((f" {len(files)} of the refused files, holding {sum(item.get('cases', 0) for item in files)} tests and "
             "scenario functions, were not given back to a designer: nothing checks what they checked." if files else "")
            + (f" {cut} scenario functions that the harness could not use as written were taken out of accepted "
               "scenario files before they ran." if cut else ""))


def _designed_gpu(config, job_dir):
    """What a designed test file that asks for GPUs can have where the job's checks run, which a
    designer and a reviewer are told (leaf_test_design.design_tests' ``gpu``): how many where the
    checks run on a node (0: none), else whether a check on this machine finds one.

    The job's freeze settles where its checks run before it designs anything, and this reads what
    it settled (check_executor.STATE in ``job_dir``) without settling anything itself: a design
    never sends the probe of a node. Where the checks run on a node, the answer is the most GPUs
    a batch of the job's checks can be given (check_executor.check_gpus: what the settings say
    of the partition such a batch goes to, and less than what a batch of the job that needed
    GPUs just asked for and did not get, whether it waited its time out or no node has so
    many), and not whether any batch of the job can have one (gpus_available): a designed file
    that asks for more than a node gives gets no batch that starts, and what the job found
    outweighs what its settings say. Anywhere else, and for a job that has settled
    nothing, it is whether a check that runs on this machine finds a GPU it can use, asked of
    the devices (check_executor.gpu_visible: a device node that answers, and an environment
    that does not hide it), not whether a device file exists."""
    from . import check_executor
    try:
        settled = json.loads((Path(job_dir) / check_executor.STATE).read_text())
    except (OSError, ValueError):
        settled = {}
    if not isinstance(settled, dict) or settled.get("kind") != "slurm" \
            or os.environ.get(check_executor.ENVIRONMENT) == "local":
        return check_executor.gpu_visible()
    return check_executor.check_gpus(config)


def _design_lacks(job_dir, leaf, missing):
    """The event of a leaf for which no designer is asked again, because every file designed for it
    failed on the original for something that is not there where the job's checks run and that
    the original's own code asks for (leaf_test_design.design_tests' ``lacking``): it names the
    leaf and what is missing (``missing``: module names, held to the form of a name)."""
    _event(job_dir, "baseline", f"No designer is asked again for the capability {leaf}: every file designed for it "
           "failed on the original because the original's own code asks for something that is not there where the "
           f"job's checks run ({', '.join(missing)}). No test of it can pass there, so it stays without a designed "
           "test. Provide what is missing in the test environment or in the original's preparation; a job's freeze "
           "is not taken again, so that takes a new job.", event_codes=["design_environment_missing"])


def _interrupted(error, config):
    """Whether the exception a design call leaves by is known to be the machine's or the job's own
    doing, so that no answer of a session caused it: an error of the machine (OSError: no room on
    the disk, a file that cannot be read or written, wherever it is raised and whatever else it
    is), a stop of the worker (WORKER_STOPS) and the loss of the compute node the job is bound to
    (check_executor.bound). Every other exception may be the doing of what a session answered,
    whatever its class: the program reading data of another shape than it expects raises a
    KeyError or a TypeError, and as well a NameError, a StopIteration, a RuntimeError or the error
    of a pattern or a subprocess. (Before, a list named the classes an answer can cause, and a
    call that left by any other stayed what the next call took from: it took the same answer and
    left the same way, each time.)"""
    from . import check_executor
    return (isinstance(error, (OSError, *WORKER_STOPS))
            or isinstance(error, check_executor.CheckExecutorUnavailable) and check_executor.bound(config))


def _design_call(design):
    """``design`` (_freeze_designed_tests) as a call that is closed however it is left
    (design_sessions): the sessions of a call that did not end are what the call that takes the
    step again need not run, so how a call was left decides whether it is such a source.

    A call that returns has ended itself: once its record is written, or as design_stopped. One
    that leaves by what is known to be the machine's or the job's own doing stays a source, and
    so do the calls it could take from (_interrupted): a stop of the worker, the loss of the
    compute node the job is bound to, an error of the machine after every session completed (no
    room for the record, a file that cannot be read), and an interrupt of the process, which is
    no Exception. They leave sessions that answered and were paid for, and the step is taken again
    without them. One that leaves by any other exception is ended as stopped, and so are the
    calls it could take from: an answer may have caused it, and the call that takes the step
    again would otherwise take the same answer over and leave the same way, every time. And
    whichever way it is left, the call is open no longer: the table of open calls keeps none of a
    process that lives on."""
    @functools.wraps(design)
    def designed(config, plan, baseline, worktree, job_dir, *, leaves=None, call=None, progress=None):
        from . import design_sessions
        call = {} if call is None else call
        try:
            return design(config, plan, baseline, worktree, job_dir, leaves=leaves, call=call, progress=progress)
        except Exception as error:
            if call.get("directory") is not None and not _interrupted(error, config):
                design_sessions.ended(call["directory"], stopped=True)
            raise
        finally:
            if call.get("directory") is not None:
                design_sessions.left(call["directory"])
    return designed


@_design_call
def _freeze_designed_tests(config, plan, baseline, worktree, job_dir, *, leaves=None, call=None, progress=None):
    """Design tests for the selected leaves the baseline left without a valid test (see leaf_test_design.design_tests).

    Runs when the job's leaf test policy keeps design on, the manifest has a knowledge
    library (a graph-contract manifest always has the one its graph states) and a retained pytest
    check, or the owner's test_template, shows how to run one test file. For a graph-contract
    manifest the tests enter through the external contract only (design_tests). Accepted tests
    are committed on the job's own branch and join the plan as contract checks. So do the tests
    the design kept as pinned (design_tests: reviewed, but passing with their leaf knocked out):
    frozen behavior checks marked ``pinned`` in the plan, whose leaf stays without a valid test
    and unverified. The record lists them apart (``pinned``) and the event counts them apart.

    The step ends at that commit. The original baseline with the designed tests is captured by
    the freeze step that follows (capture_baseline: every retained check on the original with
    their validation, which can take longer than the design), so a job can be held before it,
    wait in it and make it again, and designs made in several calls pay one capture. One event
    says so when the files are committed (code ``designed_tests_baseline``). Until that capture
    the baseline the job has is the one from before the design: ``call`` is told what was
    committed (``committed``), which the caller keeps on record (_pend_design) for the capture
    that drops this design when the original changes under it (_drop_designs).

    A designer may also write scenario files (leaf_test_design.design_tests; scenarios): accepted
    ones join the plan like the tests, as output checks whose cases are compared with what the
    original shows, and the record marks them (``scenario``, with how many cases). With the
    policy's ``scenarios`` set to "all", every selected leaf that has its valid tests gets one
    designer too, asked for scenario files alone: behavior no test of it pins is then recorded
    as well. That is one more session for each such leaf, so it is the owner's choice.

    The original tests the conversion marked for migration (the plan's ``original_checks``,
    leaf_test_design.migration_targets) are a second kind of target, also for a leaf that has its
    valid tests: its designer is given them and rewrites each through public entry points,
    leaves it out with a reason when nothing of it is public behavior, or says that its public
    behavior could not be checked where it runs. How each ended is settled in the job's record
    of the original checks (original_checks.settle): ``migrated`` by the accepted check that
    stands for it, ``excluded`` with the designer's reason once the reviewer accepted the
    exclusion (or because its capabilities are outside the selection), else it stays
    ``unverified`` and the job delivers with that gap. Those outside the selection are set aside
    whether or not tests are designed (_migration_targets). designed-tests.json says under
    ``not_migrated`` why a test that was given stays unverified, where somebody said why: its
    designer called it unverifiable, or the reviewer refused or did not review its exclusion; and
    under ``migrated_in_part`` the migrated tests of which their designer left a part out (it
    checks internal state only, needs a device that cannot be had or a capability the job leaves
    out), each with what the designer
    says of the part; and under ``places`` where the designed files of a leaf stand, for a leaf of a
    project whose own test runner collects no file in the usual directory (leaf_test_design.places:
    a directory beside the project's own tests), which one event says too (code
    ``designed_tests_placed``).

    In a job that has performance acceptance on (performance.py) the designers also write
    performance files, for every selected leaf that can have a criterion
    (leaf_test_design.performance_targets), a leaf that has its valid tests included: it gets a
    session for them alone. The accepted ones are committed with the accepted tests and are the
    files of the performance contract, which is written here
    (performance.build_contract; performance-contract.json, sealed with the contract) whenever
    the design ran, also when it accepted none. designed-tests.json lists them (``performance``).
    A benchmark file is no check of the plan. A count file's check is one, marked ``count``
    (capabilities.count_checks): it runs with the behavior checks and is none of them.
    A job without the setting does none of this.
    Returns the plan: the designed one when files were committed, else ``plan`` itself. The
    record, designed-tests.json, is frozen with the contract.

    A controller job may design again before its seal (job_tools.freeze.design_original_tests).
    Such a later call designs only for what is still open: the leaves its baseline (the newest
    capture) leaves without a valid test, but those a call since that capture gave a designer
    (design_targets: what came of their tests only the next capture says), the original tests
    still unverified (_open_migrations)
    and, with scenarios "all", the leaves no earlier call gave a designer. ``leaves`` (capability
    ids, None for all) narrows any call's targets to those leaves. Each call works in a directory
    of its own and names its checks apart (_design_place), and designed-tests.json keeps every
    call's record (_save_design). ``call``, a dict, is told what happened: ``recorded`` when this
    call wrote its record (designers ran), else the ``reason`` it did not (design_off,
    no_knowledge, no_target, no_test_template, designed_form_not_available with ``runner``,
    test_runner_not_installed with ``runner``, what was looked for and where, no_runner, design_stopped), and
    ``not_targeted``, the
    leaves ``leaves`` names that it gives no designer, by why (_untargeted), once it chose its targets.
    ``progress`` is told where the design is (leaf_test_design.design_tests: its stage, its round and
    counts), by the step that reports how far it is (job_tools.freeze._telling).

    The performance files are the owner's requirement and no target a call chooses: the job's
    first design call writes them, for every leaf that can have a criterion whatever ``leaves``
    names, and writes the contract. A call made once the job has its contract writes none and
    leaves the contract as it is: one contract numbers the criteria, and it is sealed once.

    Which leaves those are is the job's scope (performance.scope). Under "declared", the default,
    the job measures what the project itself declares: the capabilities its claims name get a
    session for benchmark files, each once, with its claims (leaf_test_design.claim_targets), and
    no other leaf gets one. A claim whose capability cannot carry a benchmark, or whose workload
    runs on a GPU where none can be had (check_executor.gpus_available), is not measured: the
    contract keeps every claim with how it ended (performance.build_contract), and one event
    says how many are not measured and why. A project that declares no performance has no
    target: the contract says so (no claim), one event says that nothing will be measured, and
    the step goes on with the tests alone. Under "leaves" every selected leaf that can have a
    criterion is a target, as before there were scopes.

    Under "declared" the contract is written when the step begins, with every claim as it stands
    then: why it can carry no benchmark, or ``design_not_run`` for a claim that is owed a session.
    So a step that ends before a designer ran (the reasons above, but no_target) leaves each claim
    with the reason the event gave. While a claim is owed a session that contract says that its
    design did not end (performance.undesigned), and the next design call is still the job's
    first for the benchmark files; the design that ends writes the contract again. The two events
    are said once in a job: by the call that finds no contract.
    """
    call = {} if call is None else call
    policy = config.get("check_validation")
    every = _migration_targets(job_dir, plan)  # every original test to migrate; those outside the selection are set aside
    coverage = baseline.get("leaf_coverage", {})
    from . import performance
    from .leaf_test_design import (DESIGNER_SECONDS, MAX_MIGRATIONS, _private_repository, _template, _with_tests,
                                   claim_targets, commit_tests, design_tests, performance_targets, scenario_launch,
                                   unassigned_migrations)
    # Performance acceptance, where the job has it on: the leaves performance files are written for, and
    # why the other selected leaves get none. ``timed`` is None for every other job. Only the job's first
    # design call writes them (``first``: the job has no performance contract yet, or one that was written
    # before a design of its benchmark files ended, performance.undesigned), for all of those leaves.
    timed = performance.settings(config)
    begun = timed is not None and (Path(job_dir) / performance.CONTRACT).is_file()  # a call of the job wrote a contract
    first = timed is not None and (not begun or _undesigned(job_dir))
    # What the job measures: what the project itself declares (the claims of the owner's setting, each with
    # the capability its benchmark belongs to), or every selected leaf that can have a criterion.
    scope = performance.scope(config) if first else None
    declared = performance.claims(config) if scope == "declared" else None  # None: the job measures its leaves
    claimed, unclaimed = {}, {}  # scope "declared": capability -> its claims; claim id -> why it is not measured
    if declared is not None:
        from . import check_executor
        # Asked only where a claim needs one: a job without such a claim asks nothing about GPUs.
        gpus = any(claim["device"] == "gpu" for claim in declared) and check_executor.gpus_available(config)
        asked = claim_targets(plan, policy or {}, declared, gpus)
        measure, claimed, unclaimed = asked
        unmeasured = {}
    else:
        asked = performance_targets(plan, policy or {}) if first else ([], {})
        measure, unmeasured = asked
    # The language of each benchmark target, as the targets' answer says it (leaf_test_design.Targets); none
    # for a target it names no language for, which is a leaf of the one command as every target was.
    spoken = getattr(asked, "languages", None) or {}
    measured = {}
    # The command claims of the manifest (performance_commands), under either scope: the first design call runs
    # the project's own benchmark command on the original and the contract keeps what its numbers showed.
    commands = _frozen_commands(config, plan, job_dir, worktree, timed) if first else None

    # What was said of each claim before this design: the submission's answer, kept with the job
    # (performance.submitted_ways), else the rows of a contract an earlier design call wrote. A claim's way is
    # that answer's, whatever the job itself has done to the claim's capability since.
    said = (performance.submitted_ways(job_dir) or _contract_ways(job_dir)) if declared is not None else {}

    def ended():
        """The owner's claims, each with why it has no benchmark where the job knows it: its capability
        cannot carry one, or what the design says of it (design_tests' ``claims``). A claim that was
        given to a session of a design that did not end says that."""
        found = measured.get("claims")
        # And its way (performance.WAYS): by a designer's benchmark, or not at all where the plan showed, before
        # any designer ran, why it can carry none. A claim that names a command claim says that itself, and has
        # no reason here: its row of the contract follows the command's (performance.claims_ended).
        # The way is what the submission said (``said``): a claim the submission called designed stays designed
        # where the job has since left its capability out or kept it as the original's, so that it is owed, and
        # reads no "the plan said so" that no receipt gave. A job that kept no such answer goes by its plan.
        return [claim if "command" in claim else
                {**claim, "way": _way(said.get(claim["id"]), claim["id"] in unclaimed), **({"reason": reason} if reason else {})}
                for claim in declared for reason in [
                    unclaimed.get(claim["id"]) or (found.get(claim["id"]) if found is not None else "design_not_run")]]

    def scope_keys():
        """What the contract says of the job's scope (performance.build_contract): nothing for a job
        whose configuration names none, as before there were scopes."""
        if "scope" not in timed:
            return {}
        return {"scope": scope, **({"claims": ended(), "gpu_place": measured.get("gpu_place"),
                                    "refused": measured.get("refused", 0)} if declared is not None else {})}

    def contract(head, tree, designed=True):
        """Write the job's performance contract from what the design accepted, at the commit that holds it.
        ``designed`` false: before the design of the benchmark files ended (performance.undesigned)."""
        if first:
            performance.write_contract(job_dir, performance.build_contract(
                tree, timed, head, measured.get("place"),
                [{key: value for key, value in item.items() if key != "content"} for item in measured.get("files", [])],
                {**unmeasured, **measured.get("leaves", dict.fromkeys(measure, "no_accepted_file"))},
                measured.get("seconds", 0.0), **scope_keys(), **({} if designed else {"designed": False}),
                **({"commands": commands["rows"], "commands_place": commands.get("place")} if commands else {})))
    if declared is not None and not declared and not commands:
        # Said once in a job, by the first call of its design (the contract it writes below is the job's last
        # word, so no later call is the first): the job's owner asked for performance acceptance.
        _event(job_dir, "baseline", "The project declares no performance (the owner's performance setting lists no "
               "claim), so no benchmark is designed and no candidate is measured. The job's result will say that no "
               "performance was declared: that is neither passed nor a gap.", event_codes=["performance_not_declared"])
    elif unclaimed and not begun:
        why = {}
        for reason in unclaimed.values():
            why[reason] = why.get(reason, 0) + 1
        _event(job_dir, "baseline", f"{len(unclaimed)} of the project's {len(declared)} performance claims get no "
               "benchmark and are reported as not measured: "
               + ", ".join(f"{count} {reason}" for reason, count in sorted(why.items())) + ".",
               event_codes=["performance_claims_not_measured"])
    if declared is not None:
        # The contract as the claims stand before any designer ran: every claim with why it can carry no
        # benchmark, or design_not_run where it is owed a session. However this step ends (no knowledge, no
        # command for a designed file, no runner, a design that stops), the job then has its claims with
        # their reasons, and what was said once is not said again. While a claim is owed a session the
        # contract says that its design did not end, and the next design call is still the one that
        # writes the benchmark files; the design that ends writes it again.
        contract(plan["git_head"], worktree, designed=not measure)
    targets = design_targets(config, job_dir, plan, baseline)
    if targets is None:
        call["reason"] = "design_off" if not policy or not policy["design"] else "no_knowledge"
        return plan
    missing, covered, migrate, given = (targets[key] for key in ("missing", "covered", "migrate", "given"))
    # The selected leaves of a compiled language that the job can build designed files for (C/C++, Rust, Go:
    # leaf_test_validity.compiled_leaves), each with the command of its own language. Such a leaf is asked for
    # files of that language, whatever the one command for a designed test file runs, and where there is none.
    # {} for a job without such a leaf, whose design is what it always was.
    from .leaf_test_design import TOOLCHAIN_MISSING, compiled_designs, compiled_unreached, compiled_untooled, unreached_entry
    from .leaf_test_validity import leaf_languages
    served = compiled_designs(plan, worktree)
    # Not among them: a leaf of such a language whose own source no knockout reaches in this tree (the build
    # shell builds none of its source files by itself, or the toolkit cannot say which). A file of its language
    # could never be shown to enter it, so none is designed for it, and why is said below.
    unreached = compiled_unreached(plan, worktree)
    # And the leaves that an earlier call of the job found to be such when its tree was first built (under a
    # CMake shell the configured build says which source files it compiles, and nothing says it before:
    # leaf_test_design.design_tests' ``unreached``). The worktree is not built, so the job's record says it.
    for leaf, entry in _unreached_before(job_dir).items():
        if leaf in served and leaf not in unreached:
            unreached[leaf] = unreached_entry(entry["language"], entry["reason"], entry.get("files"), entry.get("error"))
            del served[leaf]
    # The leaves of a language whose toolchain is not there for this job, and what the earlier calls of the job
    # found: a language that one of them could not build designed files for is not tried again (no second run
    # before the sessions, no second build), and its leaves are what they were before a job designed for it.
    untooled = compiled_untooled(plan, worktree)
    fell_before, said_before = _fallen_before(job_dir)
    languages_of = leaf_languages(plan) if untooled or fell_before else {}
    if fell_before:
        served = {leaf: record for leaf, record in served.items() if record["language"] not in fell_before}
    # A benchmark target of a compiled language (the plan named a build shell for it) that the tree does not
    # serve after all (its toolkit refuses the shell there, or is not installed) is asked for no benchmark
    # file: no_build_shell, for the leaf or for each of its claims. The one command starts no file of it.
    # (One whose own source the shell does not build has no unit that could be slowed alone: no_own_compile_unit.)
    from . import benchmark_generators
    unbuilt = [leaf for leaf in measure if leaf not in served
               and benchmark_generators.of(spoken.get(leaf)).name == benchmark_generators.COMPILED]
    if unbuilt:
        why = {leaf: "no_own_compile_unit" if leaf in unreached else "no_build_shell" for leaf in unbuilt}
        if declared is not None:
            unclaimed.update({claim["id"]: why[leaf] for leaf in unbuilt for claim in claimed.pop(leaf, [])})
        else:
            unmeasured.update(why)
        measure = [leaf for leaf in measure if leaf not in unbuilt]
    # A leaf of a compiled language whose tests are valid only without knockout evidence is a target for the
    # design of its language alone (design_targets, which reads the plan): where the tree gives that language
    # no build shell after all, or no knockout reaches the leaf, it is what it was, a leaf that has its valid tests.
    # (Each with its true reason: no knockout reaches it, the toolchain is not there, an earlier call found that
    # its language does not build, or the tree gives the language no build shell.)
    unserved = {leaf: (unreached[leaf]["reason"] if leaf in unreached else TOOLCHAIN_MISSING if leaf in untooled
                       else fell_before[languages_of[leaf]] if languages_of.get(leaf) in fell_before else "no_build_shell")
                for leaf in missing if leaf in targets["unassessed"] and (leaf not in served or leaf in untooled)}
    # The others of them are targets as before a job designed for their language: asked with the command for
    # one designed test file where that asks them, and by nobody else.
    without = {leaf: unreached[leaf] for leaf in unreached
               if leaf in missing or leaf in covered or leaf in migrate}
    missing = [leaf for leaf in missing if leaf not in unserved]
    if unserved and policy.get("scenarios") == "all":  # as any leaf that has its valid tests, for scenario files
        covered = sorted({*covered, *unserved})
    earlier, offered = _design_calls(job_dir), True
    if leaves is not None:
        named = set(leaves)
        missing, covered = [leaf for leaf in missing if leaf in named], [leaf for leaf in covered if leaf in named]
        migrate = {leaf: items for leaf, items in migrate.items() if leaf in named}

    def untargeted():
        # The owner's decision 68: the leaves ``leaves`` names that this call gives no designer, by why
        # (one that gets a designer for performance files alone is given one).
        call.pop("not_targeted", None)
        if leaves is not None:
            # What an earlier call said of a leaf that still has no knockout evidence is its reason now too:
            # never that it "has its valid tests".
            unevidenced_now = {leaf for finding in coverage.get("warnings") or () if isinstance(finding, dict)
                               and finding.get("code") in UNEVIDENCED_FINDINGS for leaf in finding.get("capabilities") or ()}
            found = _untargeted(set(leaves) - set(missing) - set(covered) - set(migrate) - set(measure), coverage,
                                policy, given, offered, targets["pending"], targets["carried"], targets["for_scope"],
                                {**{leaf: said_before.get(leaf) or fell_before[languages_of[leaf]] for leaf in unevidenced_now
                                    if leaf in said_before or languages_of.get(leaf) in fell_before}, **unserved})
            if found:
                call["not_targeted"] = found
    untargeted()
    if without and (leaves is None or set(without) & set(leaves)):
        told = sorted(leaf for leaf in without if leaves is None or leaf in leaves)
        call["leaves_without_knockout"] = {leaf: {key: without[leaf][key] for key in ("language", "reason", "files", "error")
                                                  if key in without[leaf]} for leaf in told}
        _event(job_dir, "baseline", f"No file of their own language is designed for {len(told)} selected capabilities "
               "of a compiled language (" + ", ".join(told[:10]) + (" and %d more" % (len(told) - 10) if len(told) > 10 else "")
               + "): no knockout reaches their own source, so no designed file could be shown to enter it. "
               + without[told[0]]["detail"], event_codes=sorted({without[leaf]["reason"] for leaf in told}))
    # The original tests that belong to no selected leaf: nobody is given those, and they stay unverified.
    nobody = len(unassigned_migrations(plan)) if plan["manifest"].get("original_checks") else 0
    if nobody and not earlier:  # said here, once: the step may end below without an event that could, or design nothing for them
        _event(job_dir, "baseline", f"{nobody} original tests that could not stay as written belong to no selected "
               "leaf: they are given to no designer and stay unverified.")
    if not missing and not covered and not migrate and not measure:
        contract(plan["git_head"], worktree)  # an on job whose leaves can have no criterion still says so
        call["reason"] = "no_target"
        return plan
    template = _test_template(plan, policy)
    from .leaf_test_design import RUNNER_ABSENT, absent_said, runner_absent
    # The targets of C, C++, Rust or Go source that the job has no build shell for: no file of their own language
    # is designed for them, which nothing in the job said (the readiness of the review says it before Submit).
    # Under a pytest command such a leaf is asked for pytest files, as it always was.
    from .execution_readiness import _BUILD_SHELLS, _unshelled
    from .leaf_test_validity import leaf_languages
    shellless = sorted({leaf for note in _unshelled(plan, worktree) for leaf in note["capabilities"]}
                       & {*missing, *covered, *migrate})
    if shellless:
        from . import ecosystems
        from .leaf_test_design import designed_for
        lacking_shells = sorted({leaf_languages(plan)[leaf] for leaf in shellless})
        with_pytest = template is not None and designed_for(_template(template)) == ecosystems.PYTHON
        _event(job_dir, "baseline", f"{len(shellless)} of this call's target leaves are of C, C++, Rust or Go source "
               "that the job has no build shell for (" + ", ".join(shellless[:10])
               + (f" and {len(shellless) - 10} more" if len(shellless) > 10 else "") + "): no file of their own "
               "language is designed for them, and nothing is knocked out in their code"
               + (". They are asked for pytest files with the command for one designed test file, as before a job "
                  "designed for these languages. " if with_pytest else ". ")
               + " ".join(_BUILD_SHELLS[language][1] for language in lacking_shells if language in _BUILD_SHELLS),
               event_codes=["no_build_shell"])
    # The leaves that are asked with a command of their own, which is not the one command: those of TypeScript
    # and JavaScript source beside a pytest command, or where there is none (_own_templates). Not where the
    # runner that command names is not installed: those leaves are then what they are without it.
    own = {leaf: command for leaf, command in _own_templates(plan, policy).items() if leaf not in served}
    if any(leaf in own for leaf in (*missing, *covered, *migrate, *measure)):
        gone = runner_absent(next(iter(own.values())), worktree, plan["manifest"].get("dependency_directories") or ())
        if gone is not None:
            _event(job_dir, "baseline", absent_said(gone) + " The leaves that would be asked for that runner's files "
                   "get no designer for them.", event_codes=[RUNNER_ABSENT])
            # A benchmark file of such a leaf runs under that runner too (its own command: leaf_test_design.es_measured),
            # so none is asked for: design_not_run, for the leaf or for each of its claims.
            unrun = [leaf for leaf in measure if leaf in own]
            if declared is not None:
                unclaimed.update({claim["id"]: "design_not_run" for leaf in unrun for claim in claimed.pop(leaf, [])})
            else:
                unmeasured.update(dict.fromkeys(unrun, "design_not_run"))
            measure, own = [leaf for leaf in measure if leaf not in unrun], {}
            untargeted()
            if not missing and not covered and not migrate and not measure:
                call.update(reason=RUNNER_ABSENT, runner=gone)  # nothing else is asked of this call: as where the one command's is absent
                return plan
    apart = {*served, *own}  # the leaves that are asked with a command of their own language

    def others_unasked(reason, said=None):
        """The one command for a designed test file cannot be used (``reason``, the call's; ``said``: what
        it says of the runner). Whether the call ends here: it does where no target is a leaf with a
        command of its own (``apart``), for its tests or for its benchmark files, as it always did. Else
        the targets that are no such leaves get no designer in this call (they stay gaps, which the event
        before this said), and it goes on for the leaves with a command of their own alone. Its
        performance files: a benchmark file of a compiled language is built and run by its toolkit, and
        one of a leaf of ES modules that has a command of its own runs under that command's test runner,
        so those leaves are asked for theirs, and every other leaf gets none (a benchmark file of it is
        started through the one command: design_not_run, for the leaf or for each of its claims). Where
        no leaf with a command of its own is asked for one, the call is none that writes the job's
        performance contract, as before."""
        nonlocal missing, covered, migrate, template, first, measure, unmeasured, declared, claimed
        built = [leaf for leaf in measure if leaf in apart]
        if not built and not any(leaf in apart for leaf in (*missing, *covered, *migrate)):
            call["reason"] = reason
            if said is not None:
                call["runner"] = said
            return True
        dropped = sorted({leaf for leaf in (*missing, *covered, *migrate) if leaf not in apart})
        missing, covered = [leaf for leaf in missing if leaf in apart], [leaf for leaf in covered if leaf in apart]
        migrate = {leaf: items for leaf, items in migrate.items() if leaf in apart}
        template = None
        if built:
            unasked = [leaf for leaf in measure if leaf not in apart]
            if declared is not None:
                unclaimed.update({claim["id"]: "design_not_run" for leaf in unasked for claim in claimed.get(leaf, [])})
                claimed = {leaf: items for leaf, items in claimed.items() if leaf not in unasked}
            else:
                unmeasured.update(dict.fromkeys(unasked, "design_not_run"))
            measure = built
        else:
            first, measure, unmeasured, declared, claimed = False, [], {}, None, {}
        untargeted()
        if dropped:
            _event(job_dir, "baseline", f"The {len({*missing, *covered, *migrate, *measure})} target leaves that have a command "
                   "of their own language are asked for files of that language all the same, each with its command; "
                   f"the {len(dropped)} other targets get no designer in this call.",
                   event_codes=["leaves_designed_with_their_own_command"])
        return False
    if template is None:
        # Said where a leaf waits for that command (and where nothing is designed at all, as always): a call
        # all of whose targets are leaves with a command of their own lacks nothing.
        if not apart or any(leaf not in apart for leaf in (*missing, *covered, *migrate)) \
                or not any(leaf in apart for leaf in (*missing, *covered, *migrate)):
            _event(job_dir, "baseline", _no_test_template(plan) + " and the owner "
                   "gave no check_validation test_template; leaves without a valid test stay gaps.")
        if others_unasked("no_test_template"):
            return plan
    # The covered leaves no command can run a scenario file for: a leaf of the one command where that command
    # starts no Python interpreter (so with a leaf's own command of another runner), a leaf of a compiled
    # language whose language has no scenario files.
    unlaunched = [leaf for leaf in covered if (served[leaf]["scenario"] is None if leaf in served
                                               else scenario_launch(own[leaf]) is None if leaf in own
                                               else template is None or scenario_launch(template) is None)]
    if unlaunched:
        # Said, since the owner asked for them: nothing names the interpreter that would run a scenario file.
        _event(job_dir, "baseline", "No scenario files are designed" + (
            "" if len(unlaunched) == len(covered) else f" for {len(unlaunched)} of the {len(covered)} leaves that have "
            "their valid tests (the other leaves have a command that runs one)")
            + ": the command that runs one test file does not "
            "start a Python interpreter (python -m pytest ...), so nothing says how to run a scenario file. "
            "check_validation test_template is the job's one command for a designed test file. Give check_validation "
            "test_template in that form where the leaves it asks have pytest files as their designed tests: scenario "
            "files are then designed for them. Do not give it in the place of a vitest or Jest command: no scenario "
            "file is designed for a leaf that is asked with such a command, and under a pytest command a leaf of "
            "TypeScript or JavaScript source alone is asked only where the selection holds Python source and a "
            "retained check starts its runner.", event_codes=["scenarios_not_offered"])
        covered, offered = [leaf for leaf in covered if leaf not in unlaunched], False
        untargeted()
        if not missing and not covered and not migrate and not measure:
            call["reason"] = "no_target"
            return plan
    # Before a session or a run is spent: the test runner the command names is installed where a designed file
    # would run (leaf_test_design.runner_absent). Where it is not, the step ends here, and says what it looked for.
    from .leaf_test_design import DESIGNED_RUNNERS, FORM_NOT_DESIGNED, form_not_designed_said, other_form
    waiting = other_form(template) if template is not None else None
    # What follows for the leaves, said after either reason in the words the step's other events have for it
    # (no command for a designed file, a design that stopped): one sentence for all of them.
    then = " Leaves without a valid test stay gaps."
    if waiting is not None and waiting["runner"] not in DESIGNED_RUNNERS:
        # The command starts a test runner of the table that no test file is designed for yet: no leaf could be
        # given a file, so nobody is asked.
        _event(job_dir, "baseline", form_not_designed_said(waiting) + then,
               event_codes=[FORM_NOT_DESIGNED])
        if others_unasked(FORM_NOT_DESIGNED, {"runner": waiting["runner"]}):
            return plan
    absent = runner_absent(template, worktree, plan["manifest"].get("dependency_directories") or ()) \
        if template is not None else None
    if absent is not None:
        _event(job_dir, "baseline", absent_said(absent) + then,
               event_codes=[RUNNER_ABSENT])
        if others_unasked(RUNNER_ABSENT, absent):
            return plan
    wide = covered  # the leaves asked for scenario files alone
    # The leaves this call gives a designer for tests, scenario files or original tests to migrate: what its
    # record names (a leaf given one for performance files alone is none of them, and may get the others later).
    targeted = sorted({*missing, *wide, *migrate})
    covered = sorted(set(covered) | (set(migrate) | set(measure)) - set(missing))  # every target that has its valid tests
    runner = _leaf_runner(config, job_dir)
    if runner is None:
        call["reason"] = "no_runner"
        return plan
    directory, identity = _design_place(job_dir, config["job_id"])
    call["directory"] = directory
    from . import design_sessions
    # The compiled languages whose first build fails where the checks run (the design fills it), and the leaves
    # of a compiled language that are targets only for want of knockout evidence: they are none where that is so.
    fell, unevidenced = {}, sorted(set(missing) & set(targets["unassessed"]))
    settled = {}  # leaf -> why no knockout reaches it, for the leaves the design's first build of its tree showed to be such

    def save(record):  # this call's record beside the earlier calls' (designed-tests.json)
        # One that followed an attempt that did not end says how many sessions it took over and how many it
        # ran; any other call says nothing of it.
        counted = kept.counts()
        record = {**record, "leaves": targeted, **({"sessions_taken_over": counted} if counted else {})}
        _save_design(job_dir, earlier, record, plan, every)
        # The call ends here, once its record is written: nothing is taken from its sessions any more, nor
        # from the attempts it took from. Not before: a call that cannot write its record (no room) has no
        # result, and it and they stay what the call that takes the step again takes from.
        design_sessions.ended(directory)
        # What the caller reports of this call alone: its record, and how each leaf's original tests given to
        # migrate now stand in the job's record of the original checks (migrated, excluded, unverified).
        call.update(recorded=True, record=record,
                    migration={leaf: _migration_counts(job_dir, plan, [item["test"] for item in items])
                               for leaf, items in migrate.items()})
        if counted:
            _event(job_dir, "baseline", f"{counted['taken_over']} sessions of this design were taken over from the "
                   f"attempt that did not end, and {counted['ran']} ran.", event_codes=["design_sessions_taken_over"])
    start_by, deadline = _design_window(config)
    # A designer reads its whole leaf: it may take as long as the owner says (designer_seconds), else the
    # default, or the leaf runner's own limit if longer. Its reviewer reads up to eight designers' files and
    # gets no less than the default (_leaf_session).
    designer = {**runner, "run_timeout": float(policy["designer_seconds"]) if "designer_seconds" in policy
                else max(runner["run_timeout"], DESIGNER_SECONDS)}
    # Every session of this call gets the key of what it reads, and a session whose key is that of one an
    # earlier call of this step completed before it was interrupted takes that one's answer and files and is
    # not run (design_sessions). What all of the call's sessions read through the job: the original's commit
    # and how often its environment was prepared, the plan, the leaf test policy, this call's targets and the
    # nanolize that runs. Another one of these, and nothing is taken over at all. A session that starts with
    # less than the whole time of its role, because the window of the design is closing, is taken from no more.
    kept = design_sessions.opened(directory, _design_reads(config, plan, policy, {
        "missing": missing, "covered": covered, "scenarios": wide, "migrate": migrate, "measure": measure,
        "leaves": None if leaves is None else sorted(leaves)}), _design_before(job_dir, directory),
        {"test_designer": designer["run_timeout"], "test_reviewer": _leaf_session(runner, policy)["run_timeout"]})
    if kept.offered:
        _event(job_dir, "baseline", "This design step is taken again after an attempt at it that did not end. "
               f"{kept.offered} designer and reviewer sessions of that attempt completed: each is taken over, "
               "with its answer and files, where a session of this call reads exactly what it read, and is not run "
               "again. Every trial runs again.", event_codes=["design_taken_again"])
    # No session runs past the time rounds may start in (a third of what the job has left): said, so a
    # limit the owner set and the job's time cannot give does not read as the one the designers had.
    most, limit = max(0, start_by - time.time()), designer["run_timeout"]
    cut = (f" A designer gets {int(most)} s, not the {limit:g} s "
           + ("of designer_seconds" if "designer_seconds" in policy else "a designer has by default")
           + ": sessions end with the third of the job's remaining time that rounds start in."
           if most < limit else "")
    total = sum(len(tests) for tests in migrate.values())
    batched = any(len(tests) > MAX_MIGRATIONS for tests in migrate.values())  # such a leaf has several sessions a round
    unevidenced = [leaf for leaf in missing if leaf in targets["unassessed"]]  # (design_targets)
    # Of them, the leaves in which a designed file's knockout has nothing to change either (leaf_test_validity.
    # compiled_sources has no entry for a leaf of a compiled language that owns no file but headers).
    from .leaf_test_validity import compiled_sources
    knocked = compiled_sources(plan, worktree) if unevidenced else {}
    unknockable = sorted(leaf for leaf in unevidenced if leaf in served and leaf not in knocked)
    # A design that is asked for performance files alone says so: no leaf of it is asked for a test.
    alone = first and not missing and not wide and not migrate
    owed = sum(len(items) for items in claimed.values())  # scope "declared": the claims that get a benchmark session
    _event(job_dir, "baseline",
           (f"Designing benchmark files for {owed} performance claims of the project, in the sessions of "
            f"{len(measure)} selected leaves" if alone and declared is not None
            else f"Designing performance files for {len(measure)} selected leaves" if alone
            else f"Designing tests for {len(missing)} selected leaves without a valid test" if missing
            else "Designing" if wide else "Designing tests")
           + ((" and" if missing else "") + f" scenario files for {len(wide)} selected leaves that have their valid tests"
              if wide else "") + "."
           + (f" {total} original tests that could not stay as written are given to the "
              f"designers of {len(migrate)} leaves to migrate" + (f", at most {MAX_MIGRATIONS} to a session" if batched else "")
              + "." if migrate else "")
           + (f" Benchmark files are designed for {owed} performance claims of the project, in the sessions of "
              f"{len(measure)} selected leaves." if first and not alone and declared is not None and measure
              else "" if declared is not None  # nothing to design for: said above, where it was decided
              else f" Performance files are designed for {len(measure)} selected leaves." if first and not alone
              else "")
           # Said, so that "without a valid test" does not read as what the baseline found of these leaves.
           + (f" {len(unevidenced)} of those leaves are of a compiled language and have tests that are valid only "
              "without knockout evidence (the project's own checks pass, and nothing can be knocked out under them, "
              "or one of them fails only without what a preparation built from the leaf's files): "
              "tests of their own language are designed for them, and their checks keep counting."
              + (f" In {len(unknockable)} of them ({', '.join(unknockable[:10])}"
                 + (f" and {len(unknockable) - 10} more" if len(unknockable) > 10 else "") + ") nothing can be knocked "
                 "out under a designed file either (their code is all in headers): a file is accepted for such a "
                 "leaf without a knockout and counts without dynamic evidence too." if unknockable else "")
              if unevidenced else "") + cut)
    left_out, not_migrated, handed, unrevised, parts = [], [], [], [], []
    placed = {}  # leaf -> where its designed files stand, where that is not the usual directory (design_tests)
    try:  # nothing in the worktree changes before the tests are accepted
        directory.mkdir(mode=0o700)
        tree = _private_repository(worktree, plan["git_head"], directory / "tree")
        # The native binaries a build left in the original (a preparation's extension or library, git-ignored),
        # as the baseline's knockouts lend them to their exports: the designed tests' trials, and the designers
        # who run their drafts in copies of this tree, run with what the original's checks ran with. And what
        # the baseline recorded of the other entries the original's preparation left (a generated module): the
        # tree is lent them, and the exports its trials knock leaves out in are lent them from the tree.
        from .leaf_test_validity import _lend_built
        lent = baseline.get("prepared")
        _lend_built(worktree, tree, lent)
        accepted, rejected, failures, _ = design_tests(tree, plan["git_head"], plan, missing + covered, policy,
                                                       _template(template) if template is not None else None,
                                                       directory, identity,
                                                       designer, _leaf_session(runner, policy), deadline=deadline,
                                                       start_by=start_by,
                                                       covered=covered, migrate=migrate, left_out=left_out,
                                                       not_migrated=not_migrated, given=handed, unrevised=unrevised,
                                                       progress=progress,
                                                       # Of the covered leaves, those this call gives scenario files:
                                                       # not one covered for its performance files or its original
                                                       # tests alone (it was not named, or an earlier call gave it them).
                                                       scenario_leaves=wide,
                                                       # In a job whose selection removes source: the accepted files are
                                                       # tried without the removed capabilities too (None otherwise).
                                                       scope=_scope_trial(job_dir, plan, worktree,
                                                                          config.get("project_subdir", "")),
                                                       # What that tree leaves out, as the job recorded it: the
                                                       # capabilities a designer is told the job leaves out.
                                                       **_scope_removed(job_dir, plan),
                                                       **({"prepared": lent} if lent else {}),
                                                       # Said at once, in an event that names what is missing: a
                                                       # leaf whose files fail for what the place of the checks lacks.
                                                       lacking=functools.partial(_design_lacks, job_dir),
                                                       # Whether a designed file that asks for a GPU can have one.
                                                       gpu=_designed_gpu(config, job_dir),
                                                       # What a designer left out of a test that counts as migrated.
                                                       parts=parts, placed=placed,
                                                       # The leaves of a compiled language, each asked for files
                                                       # of its own language (nothing for a job without one).
                                                       **({"compiled": served, "fallen": fell,
                                                           # Targets for want of knockout evidence alone (D9).
                                                           "evidence": unevidenced,
                                                           # What the tree's first build settles of them.
                                                           "unreached": settled} if served else {}),
                                                       # And the leaves asked with a command of their own.
                                                       **({"own": {leaf: _template(command) for leaf, command in own.items()}}
                                                          if own else {}),
                                                       # A job in parallel mode that widens: a round's files are tried as
                                                       # their designers end, and the accepted ones are held together by
                                                       # the capture that follows, not once more before it.
                                                       waves=_freeze_wide(config), together=not _freeze_wide(config),
                                                       **({"performance": timed, "measure": measure,
                                                           "measured": measured,
                                                           # Scope "declared": the claims each of those leaves is given.
                                                           **({"claims": claimed} if declared is not None else {})}
                                                          if first else {}))
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, WORKER_STOPS):
            raise  # the worker's own stop (its watchdog's, a hold) raised while tests were designed: no failure of theirs
        from . import check_executor
        if isinstance(error, check_executor.CheckExecutorUnavailable) and check_executor.bound(config):
            # A trial could not run because the compute node a pair's main job is bound to cannot be used: no
            # fault of the design, and no reason to seal with its leaves as gaps. Raised as from a capture: the
            # job waits for its owner, and a resumed freeze designs again (nothing was committed: trials come first).
            raise
        _event(job_dir, "baseline",
               "Test design stopped; leaves without a valid test stay gaps: " + type(error).__name__)
        # What stopped it, for the owner: the event names the kind alone, and a message may name a path.
        _save(job_dir / "design-failure.json", {"schema_version": 1, "type": type(error).__name__,
                                                "message": str(error)[:2000]})
        call["reason"] = "design_stopped"
        # It ended on an error of the design, which one of its sessions' answers may have caused: neither it
        # nor the attempts it could take sessions from are a source for a later call. Not on an error of the
        # machine (no room, a file that could not be read): no answer caused that, and the sessions that
        # completed stay what a later call of the step may take.
        if not isinstance(error, OSError):
            design_sessions.ended(directory, stopped=True)
        return plan
    def listed(tests):
        return [{"path": test["path"], "capability": test["capability"], "check": test["check"]["name"],
                 **({"scenario": True, "cases": len(test.get("cases", []))} if test.get("scenario") else {}),
                 # The compiled language the file is written in, where its leaf is asked for such files.
                 **({"language": test["language"]} if test.get("language") else {}),
                 # Such a file that was accepted without a knockout: its leaf has nothing a knockout could
                 # change (its code is all in headers), so the file counts for it without dynamic evidence.
                 **({"knockout_skipped": True} if test.get("knockout_skipped") else {}),
                 # The file's test functions, or a scenario file's case names (leaf_test_design.design_tests'
                 # ``names``): what the owner's run page shows a check with. Never given to an author.
                 "names": list(test.get("names", [])),
                 **({"migrates": len(test["migrates"])} if test.get("migrates") else {}),
                 # Which knockout made the file a valid test, where it was the weaker one: it failed only
                 # without what a preparation built from its leaf's files (leaf_test_design._trial).
                 **({"knockout": test["knockout"]} if test.get("knockout") else {}),
                 # The GPUs the file's designer says it needs: its check asks for them in every run.
                 **({"gpus": test["gpus"]} if test.get("gpus") else {}),
                 # The scenario functions taken out of the file before it ran, each with the gate's code.
                 **({"cut": test["cut"]} if test.get("cut") else {}),
                 **({"dropped_labels": test["dropped_labels"]} if "dropped_labels" in test else {})} for test in tests]
    valid, pinned = ([test for test in accepted if bool(test.get("pinned")) is kept] for kept in (False, True))
    for language, entry in sorted(fell.items()):
        # Said once a language, with the reason of the run before its designers: what became of its leaves.
        asked_as_before = entry["asked_with_the_one_command"]
        _event(job_dir, "baseline", "No file of " + language + " source could be built where the job's checks run, so no "
               "test of that language is designed (" + entry["status"] + "). Its " + str(len(entry["leaves"]))
               + " capabilities are what they were before a job designed for that language: "
               + (str(len(asked_as_before)) + " asked with the command for one designed test file (" + ", ".join(
                   asked_as_before[:10]) + ")" if asked_as_before else "none is asked with the command for one "
                  "designed test file") + ". " + entry["detail"], event_codes=[entry["status"]])
    if settled:
        # The leaves whose own source the first build of the design's tree compiles nothing of: said once, with
        # what became of them, and kept as the leaves without a knockout that the job knew of before it built
        # are (the record's leaves_without_knockout, which the later calls of the job read: _unreached_before).
        told, asked_as_before = sorted(settled), sorted(leaf for leaf in settled if settled[leaf]["asked_with_the_one_command"])
        call["leaves_without_knockout"] = {**(call.get("leaves_without_knockout") or {}), **{
            leaf: {key: settled[leaf][key] for key in ("language", "reason", "files", "error") if key in settled[leaf]}
            for leaf in told}}
        _event(job_dir, "baseline", f"No file of their own language is designed for {len(told)} selected capabilities "
               "of a compiled language (" + ", ".join(told[:10]) + (" and %d more" % (len(told) - 10) if len(told) > 10 else "")
               + "): the first build of the project where the job's checks run compiles none of their own source "
               "files, so no knockout reaches them and no designed file could be shown to enter them. They are what "
               "they were before a job designed for that language: "
               + (str(len(asked_as_before)) + " asked with the command for one designed test file (" + ", ".join(
                   asked_as_before[:10]) + ")" if asked_as_before else "none is asked with the command for one "
                  "designed test file") + ". " + settled[told[0]]["detail"],
               event_codes=sorted({settled[leaf]["reason"] for leaf in told}))
    # The original tests of a leaf that was asked for files of its own compiled language: given to no designer
    # (leaf_test_design.design_tests: an original test is a pytest test), so they stay unverified. Not those of a
    # leaf whose language could not be built and that was asked as before, nor of one the first build settled so.
    still_compiled = set(served) - {leaf for entry in fell.values() for leaf in entry["leaves"]} - set(settled)
    unoffered = {leaf: len(items) for leaf, items in sorted(migrate.items()) if leaf in still_compiled}
    if unoffered:
        _event(job_dir, "baseline", f"{sum(unoffered.values())} original tests that could not stay as written belong to "
               f"{len(unoffered)} capabilities whose own source is of a compiled language ("
               + ", ".join(list(unoffered)[:10]) + (f" and {len(unoffered) - 10} more" if len(unoffered) > 10 else "")
               + "): the designer of such a capability writes files of that language, and an original test of the "
               "project is a pytest test, so they are given to no designer and stay unverified.",
               event_codes=["original_tests_not_offered"])
    finished = sum(1 for item in failures if item.get("drafts"))  # sessions whose files a finishing session got
    # How each original test given to a designer ended, settled in the job's record of the original checks.
    migrated = _settle_migration(job_dir, plan, migrate, [], accepted, left_out, handed=handed,
                                 not_migrated=not_migrated, unassigned=nobody, parts=parts) if migrate or nobody else None
    record = {"schema_version": 1, "rejected": rejected, "runner_failures": failures, "accepted": listed(valid),
              **({"pinned": listed(pinned)} if pinned else {}), **({"migration": migrated} if migrated else {}),
              # The compiled languages no file of which could be built where the checks run, each with why and with
              # what became of its leaves (leaf_test_design.design_tests' ``fallen``).
              **({"languages_not_designed": fell} if fell else {}),
              # The leaves of a compiled language whose own source no knockout reaches, each with why: no file of
              # its language is designed for such a leaf (leaf_test_design.compiled_unreached).
              **({"leaves_without_knockout": call["leaves_without_knockout"]} if call.get("leaves_without_knockout") else {}),
              # The compiled leaves whose original tests were given to no designer, with how many each has.
              **({"original_tests_not_offered": unoffered} if unoffered else {}),
              **({"not_migrated": not_migrated} if not_migrated else {}),
              # The migrated tests of which their designer left a part out, with what it says of the part.
              **({"migrated_in_part": parts} if parts else {}),
              # The refused files that no designer was asked to correct.
              **({"unrevised": unrevised} if unrevised else {}),
              # Where the designed files of a leaf stand, where the project's test runner collects none under
              # the usual directory (leaf_test_design.places): only of such a leaf.
              **({"places": dict(sorted(placed.items()))} if placed else {}),
              **_performance_designed(measured, unmeasured, claims=None if declared is None else ended(),
                                      commands=(commands or {}).get("rows"))[0]}
    save(record)
    if placed:
        from .leaf_assignment import DESIGNED_TESTS
        _event(job_dir, "baseline", "The project's own configuration of its test runner collects no test file under "
               + DESIGNED_TESTS + ", so the designed files of " + str(len(placed)) + " leaves stand beside the project's "
               "own tests, where a file with one passing test was collected and passed: "
               + ", ".join(leaf + " under " + place for leaf, place in sorted(placed.items())[:20])
               + (" and %d more" % (len(placed) - 20) if len(placed) > 20 else "") + ". They are designed tests like "
               "any other, the verifier's files, and each of those directories is the verifier's whole: no candidate "
               "holds a file of an author's there.", event_codes=["designed_tests_placed"])
    plain, shown = ([test for test in valid if bool(test.get("scenario")) is kind] for kind in (False, True))
    # The rejected proposals of each kind, said apart: a design that only wrote scenario files must not
    # read as one whose tests were rejected.
    refused = sum(1 for item in rejected if item.get("scenario"))
    slow = sum(1 for item in rejected if item.get("performance"))  # performance files: none without the setting
    unbuilt = sum(1 for test in valid if test.get("knockout"))
    skipped = [test for test in valid if test.get("knockout_skipped")]  # of a compiled leaf with nothing to knock out
    _event(job_dir, "baseline", f"Accepted {len(plain)} designed tests for "
           f"{len({test['capability'] for test in plain})} leaves; {len(rejected) - refused - slow} proposals rejected."
           # Counted apart: a scenario asserts nothing a designer wrote, its cases are what the original shows.
           + (f" Accepted {len(shown)} scenario files with {sum(len(test.get('cases', [])) for test in shown)} cases for "
              f"{len({test['capability'] for test in shown})} leaves; {refused} scenario files rejected. What each case "
              "shows on the original is what a candidate must show." if shown or refused else "")
           # Which knockout validated them, where it was the weaker one (leaf_test_design._trial).
           + (f" {unbuilt} of the accepted tests failed only without what the original's preparation built from "
              "their capability's own files, and with no knockout of its Python functions: they need the built "
              "product, which does not show which function of it they check." if unbuilt else "")
           # A compiled leaf whose code is all in headers: nothing was knocked out under its files.
           + (f" {len(skipped)} of the accepted files, of {len({test['capability'] for test in skipped})} capabilities "
              "of a compiled language in which nothing can be knocked out (their code is all in headers, which are "
              "compiled into the files that include them), were accepted without a knockout: they count for those "
              "capabilities without dynamic evidence, as the project's own checks of them do." if skipped else "")
           + (_migration_ended(migrated) if migrate else "")
           + (f" {len(parts)} of the migrated tests were migrated without a part of them that their designer names "
              "(it checks internal state only, it runs only on a device that cannot be had where the job's checks "
              "run, or it needs a capability the job leaves out): nothing checks that part." if parts else "")
           + (_performance_designed(measured, unmeasured, slow, None if declared is None else ended(),
                                    (commands or {}).get("rows"))[1] if first else "")
           + (f" Kept {len(pinned)} more as pinned checks for {len({test['capability'] for test in pinned})} leaves: "
              "they passed on the original and their review, but also with their leaf knocked out, so these "
              "leaves stay without a valid test." if pinned else "")
           # Said, so a round that took two sessions for a leaf does not read as one that took one.
           + (f" {finished} designer sessions ended without their answer and left test files; a finishing "
              "session took each one's files over." if finished else "")
           + _unreviewed_designs(rejected) + _unrevised_designs(unrevised, accepted) + _lost_designs(failures),
           **({"event_codes": ["designed_tests_pinned"]} if pinned else {}))
    # The accepted performance files: committed with the tests. A benchmark file is never a check of the plan.
    # A count file is one, marked (capabilities.count_checks): it runs with the behavior checks, in the capture
    # that follows and in every full comparison, and is judged apart as the performance criteria its tests are.
    files = measured.get("files", [])
    counted = [{"check": {**item["check"], "count": True}} for item in files if item["kind"] == "count"]
    if not accepted and not files:
        contract(plan["git_head"], worktree)
        return plan
    commit_tests(worktree, accepted + files)  # on the job's branch, so knockouts export them with the original
    designed = _replan(config, worktree, _with_tests(plan["manifest"], accepted + counted, worktree), like=plan)
    contract(designed["git_head"], worktree)
    # What the capture that follows needs to drop this design when the original changes under it (_drop_designs):
    # the files it committed, the original tests it settled, and the performance contract as it is written again
    # without the files that went with the commit (their leaves then have no accepted file).
    call["committed"] = {
        "leaves": targeted,
        "accepted": [{"capability": test["capability"], "path": test["path"],
                      **({"scenario": True} if test.get("scenario") else {}),
                      **({"migrates": sorted(test["migrates"])} if test.get("migrates") else {})} for test in accepted],
        "migrate": {leaf: [item["test"] for item in items] for leaf, items in migrate.items()},
        "left_out": [{"test": item["test"], "reason": item["reason"]} for item in left_out],
        **({"performance": {
            "files": len(files), "place": measured.get("place"), "seconds": measured.get("seconds", 0.0),
            "leaves": {**unmeasured, **measured.get("leaves", dict.fromkeys(measure, "no_accepted_file")),
                       **dict.fromkeys(sorted({item["capability"] for item in files}), "no_accepted_file")},
            # The job's scope and, under "declared", its claims as they stand without the files of this
            # commit: one that had a benchmark there has no accepted file any more.
            **{key: value for key, value in scope_keys().items() if key != "gpu_place"}}}
           if first else {})}
    # Said when the step ends: the capture is the job's next step, and may take longer than the design did.
    # The performance files of the commit are said apart: they are no designed tests (only an on job has any).
    _event(job_dir, "baseline", f"Committed {len(accepted)} designed files"
           + (f" and {len(files)} performance files" if files else "") + " on the original. The original baseline "
           f"is captured again with them by the job's next step: {len(designed['checks'].get('retained', []))} checks, "
           "validating leaf tests with repeated runs and leaf knockouts."
           # Said apart: they run in that capture and are no behavior checks (no knockout, no leaf's test).
           + (f" The {len(counted)} count files run there too, as the performance criteria they are."
              if counted else ""), event_codes=["designed_tests_baseline"])
    return designed


SCOPE_CONTROL = "scope-control.json"  # in a job directory while designed files stand in the original's worktree (_scope_trial)


def _scope_control_left(job_dir, original):
    """Take out of the original's worktree what a control run of designed files left there
    (_scope_trial): of what SCOPE_CONTROL names, the files that are there and that Git does not
    track, and then the folders the run made, where they hold nothing else. Such a run takes its
    files out itself when it ends, however it ends; this is for one whose worker was killed in the
    middle, where a design of the job begins again (its owner calls the tool by hand: a job whose
    worker was killed in its freeze is not resumed). A file left there would be in the way of the
    commit of that design (leaf_test_design.commit_tests writes new files only) and would run with
    the original's own tests in the next capture.

    Nothing is raised: where a file cannot be read, removed or asked of Git, the record stays for
    the next time, and whoever called goes on (the worker's own stops pass)."""
    marker, original = Path(job_dir) / SCOPE_CONTROL, Path(original)
    try:
        try:
            named = json.loads(marker.read_text(encoding="utf-8"))
        except ValueError:
            named = None
        named = named if isinstance(named, dict) else {}
        inside = lambda path: original.resolve() in path.resolve().parents  # below the original, never through a link out
        for name in named.get("paths") if isinstance(named.get("paths"), list) else ():
            target = original / name if isinstance(name, str) else None
            if target is None or target.is_symlink() or not target.is_file() or not inside(target):
                continue
            if _git(original, "ls-files", "--error-unmatch", "--", name, check=False).returncode == 0:
                continue  # a file of the original: a design committed it since
            target.unlink(missing_ok=True)
        # The folders the run made (those that were not there before it), deepest first: one that holds something
        # else stays, and a folder that was there before is not looked at.
        folders = [name for name in named.get("folders") or () if isinstance(name, str)] if isinstance(named.get("folders"), list) else []
        for name in sorted(folders, key=lambda name: name.count("/"), reverse=True):
            folder = original / name
            if folder.is_dir() and not folder.is_symlink() and inside(folder):
                try:
                    folder.rmdir()
                except OSError:
                    pass  # it holds something else
        marker.unlink(missing_ok=True)
    except (OSError, RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, WORKER_STOPS):
            raise


# How a run of the scope baseline ended that built its tree, and so wrote the record's lists of what that tree
# leaves out (job_tools.freeze._scope_run_in writes them right after the build, before any check runs). A run
# that ended "unavailable" may have ended before the build, with the lists of an earlier plan still in the record.
SCOPE_BUILT = ("passed", "failed", "undecided", "not_prepared")


def _scope_removed(job_dir, plan):
    """design_tests' ``removed``, as its keyword: what the job's scope baseline tree of ``plan`` leaves
    out, by the lists the job recorded when it built that tree (path -> owners under ``source`` and
    ``resources``), which a refusal for the scope names a capability from (_scope_trial).

    Only where the record's lists are those of THIS plan's tree: the record lives across the plans of
    one job and its lists have one writer, a run that built its tree. So the record's newest run must
    be one that built it (SCOPE_BUILT), at the plan's commit and of this very plan (a run names its
    plan by the digest a capture binds it by: capability_verification.plan_digest). {} otherwise, and
    for a job without such a record: the design then reads the plan. Before, the commit alone was
    asked: where the job had planned again at the same commit (it settled what it cannot verify) or
    the newest plan's tree could not be built, the designers were told the capabilities the plan
    before removed, also one the plan now keeps, and not one it newly removes."""
    from . import scope_baseline as scoping
    record = scoping.load(job_dir) or {}
    runs = record.get("runs")
    last = runs[-1] if isinstance(runs, list) and runs and isinstance(runs[-1], dict) else {}
    lists = record.get("removed")
    known = (isinstance(lists, dict) and last.get("status") in SCOPE_BUILT and last.get("commit") == plan["git_head"]
             and last.get("plan_sha256") == scoped.plan_digest(plan))
    return {"removed": {key: lists.get(key) or {} for key in ("source", "resources")}} if known else {}


def _scope_trial(job_dir, plan, original, project_subdir=""):
    """What a design of the job tries its accepted files with (leaf_test_design.design_tests'
    ``scope``), or None: the job has no scope baseline tree for ``plan`` (its selection removes no
    source, a fixed job, a tree that could not be built or prepared, one of another commit).

    The callable runs the files in that tree (scope_baseline.designed) and returns, for each that
    passes on the original and fails there, the refusal its designer reads: the code
    leaf_test_design.OUT_OF_SCOPE and a sentence with the file's own test functions that fail, the
    file or module the output names as missing and the removed capability that has it (or that
    the output names none). A run that cannot be made refuses nothing, and one event says so: the
    files are then held to the scope by the capture that follows the design, which records what
    fails there.

    "Passes on the original" is established here, as the freeze establishes it for a retained
    check: a file that fails in the tree runs once more on the job's unchanged original
    (``original``, prepared by the same recipes as the tree), and only one that passes there is
    refused. The file's trial ran elsewhere (the design's private repository, with the original's
    binaries lent), so without this run a file that fails in the tree for the machine, the moment
    or the preparation was refused with a cause nobody had established, and its designer was told
    to take out a dependency it does not have. The files stand in the original's worktree for
    that run only (SCOPE_CONTROL names them meanwhile: _scope_control_left)."""
    from . import scope_baseline as scoping
    job_dir, tree = Path(job_dir), Path(job_dir) / scoping.TREE / project_subdir
    _scope_control_left(job_dir, original)  # of a control run whose worker was killed
    record = scoping.load(job_dir)
    last = ((record or {}).get("runs") or [{}])[-1]
    # A run with a result, or one that is undecided only for what it could not confirm (some check failed in
    # the tree once and not twice, or on the original too, while others passed there): its tree gave verdicts.
    # Not one in which no check did, nor a tree that could not be built or prepared.
    usable = last.get("status") in ("passed", "failed") or (
        last.get("status") == "undecided" and type(last.get("passed")) is int and last["passed"] > 0)
    # Not where the tree holds a kept file that cannot be imported in it (the run attributed nothing): a designed
    # file that imports such a file fails there whatever it needs, and would be refused for nothing.
    if not tree.is_dir() or not usable or last.get("commit") != plan["git_head"] or last.get("attributed") is not True:
        return None
    known = {}

    def lists():
        if not known:
            files = [name for name in _git(original, "ls-files", "-z").stdout.decode("utf-8", "surrogateescape").split("\0") if name]
            removed = record.get("removed") or {"source": {}, "resources": {}}
            gone = {name for name in [*removed["source"], *removed["resources"]] if name in set(files)}
            known.update(found=removed, project=scoping.Project(original, gone, [name for name in files if name.endswith(".py")]))
        return known["found"], known["project"]

    def control(failed, tests, oracles, beside):
        """``failed`` (scope_baseline.designed's, of the tree) without the files that do not pass on
        the unchanged original either, and how many those are."""
        again = [test for test in tests if test["path"] in failed]
        others = [test for test in (*beside, *tests) if test["path"] not in failed]  # in the tree while they ran
        passes, root = set(), Path(original)
        paths = sorted({test["path"] for test in (*again, *others) if not os.path.lexists(root / test["path"])})
        # What the run will write, and the folders it will make for that: all that a killed run can leave behind.
        folders = sorted({parent.relative_to(root).as_posix() for name in paths for parent in (root / name).parents
                          if root in parent.parents and not os.path.lexists(parent)})
        _save(job_dir / SCOPE_CONTROL, {"schema_version": 1, "paths": paths, "folders": folders})
        before, written = new_files(), []
        try:
            scoping.designed(original, again, oracles, others, passed=passes)
        finally:
            _scope_control_left(job_dir, original)
            # What a file wrote where it ran (an output it left in the working directory): no file of the
            # original, and with it there the original would not be the one the job's baselines observed.
            # Nothing of this clean-up may take the place of what ended the run.
            try:
                after = new_files()
                for name in sorted(after - before) if before is not None and after is not None else ():
                    target = root / name
                    if not target.is_symlink() and target.is_file() and root.resolve() in target.resolve().parents:
                        target.unlink(missing_ok=True)
                        written.append(name)
            except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                if isinstance(error, WORKER_STOPS):
                    raise
        if written:
            _event(job_dir, "baseline", f"{len(written)} files that designed files wrote while they ran on the "
                   "unchanged original were taken out of its worktree again.", event_codes=["scope_trial_left_files"])
        left = {path: item for path, item in failed.items() if path in passes}
        return left, len(failed) - len(left)

    def new_files():
        """The files of the original's worktree that Git neither tracks nor ignores; None where Git does not say."""
        try:
            listed = _git(original, "ls-files", "--others", "--exclude-standard", "-z", check=False)
        except (OSError, subprocess.SubprocessError) as error:
            if isinstance(error, WORKER_STOPS):
                raise
            return None
        return None if listed.returncode else {name for name in listed.stdout.decode("utf-8", "surrogateescape").split("\0") if name}

    def unbuilt_for_the_scope(tests, unbuilt, editions):
        """The files of a compiled language among ``tests`` whose own build gave no program in the tree
        (``unbuilt``: scope_baseline.designed's), as files that fail there: {path: item}. A file is one
        only where the project itself builds with the language's build shell without what the selection
        leaves out: what a designed file needs of a removed capability shows when it is built (a header
        that is gone, a symbol that does not link), and so does a project that does not build.

        ``editions`` ({language: True, False or None}) is what the design's run before the sessions found
        for each language in a tree that holds what a candidate of the selection holds
        (leaf_test_design._edition_probe: the file with one passing case built there, did not, or nothing
        is known). Where it built and the compiler names a place in the designed file itself, the file's
        build is the file's, and nothing is built again. Where it did not build, no designed file is
        refused for its build. In every other case (nothing is known of that tree, or the compiler names
        no place in the file: a symbol that does not link, a header of the project that needs a removed
        one) the question is asked of this tree, which holds more than a candidate does (the files that
        no capability owns), with the same file of one passing case (_compiled_probe), once a language:
        where that does not build here either, the tree says nothing of the designed files."""
        from .leaf_test_design import _compiled_probe, compiled_designs
        by_path, builds, records, found = {test["path"]: test for test in tests}, {}, None, {}
        for path, current in unbuilt.items():
            language = by_path[path].get("language")
            if not language:
                continue
            build = current.get("build") if isinstance(current.get("build"), dict) else {}
            own = any(isinstance(place, dict) and place.get("file") == path for place in build.get("places") or ())
            if editions.get(language) is True and own:
                found[path] = {"cases": None, "output": scoping._said(current), "build": current}
                continue
            if language not in builds:
                records = compiled_designs(plan, tree) if records is None else records
                record = next((record for record in records.values() if record["language"] == language), None)
                builds[language] = (editions.get(language) is not False and record is not None
                                    and _compiled_probe(tree, record)[0] is None)
            if builds[language]:
                found[path] = {"cases": None, "output": scoping._said(current), "build": current}
        return found

    def trial(tests, oracles, beside=(), editions=None):
        from .leaf_test_design import MAX_NAME, MAX_NAMED, OUT_OF_SCOPE, _build_note
        try:
            unbuilt = {}
            failed, unconfirmed = scoping.designed(tree, tests, oracles, beside, unbuilt=unbuilt), 0
            if unbuilt:
                failed.update(unbuilt_for_the_scope(tests, unbuilt, editions or {}))
            if failed:
                failed, unconfirmed = control(failed, tests, oracles, beside)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.SubprocessError) as error:
            if isinstance(error, WORKER_STOPS):
                raise  # the worker's own stop: no failure of this run
            _event(job_dir, "baseline", "The designed files could not be tried in the scope baseline tree, or once "
                   "more on the unchanged original (" + type(error).__name__ + "): none is refused for it here, and "
                   "the capture that follows the design records what fails without the removed capabilities.",
                   event_codes=["scope_trial_unavailable"])
            return {}
        if unconfirmed:
            _event(job_dir, "baseline", f"{unconfirmed} designed files failed in the scope baseline tree and did not "
                   "pass on the unchanged original either (or gave no verdict there): none of them is refused for "
                   "the scope.", event_codes=["scope_trial_not_confirmed"])
        refused = {}
        for path, item in failed.items():
            found, project = lists()
            lacking = scoping.missing(item["output"], project, found, plan)
            cases = [str(case).rpartition("::")[2][:MAX_NAME] for case in item["cases"] or ()]
            # What the designer can act on. Where the output names something the job leaves out, that; where it
            # names nothing, that is said, and no dependency is named that nobody found.
            consequence = prompts.text("test_designer.feedback.scope.consequence")
            what = (prompts.render("test_designer.feedback.scope.unnamed", consequence=consequence)
                    if lacking is None else prompts.render(
                        "test_designer.feedback.scope.named", consequence=consequence,
                        thing=("the file " + lacking["file"] if "file" in lacking
                               else "the module " + lacking["module"]
                                    + (" (the name " + lacking["name"] + ")" if "name" in lacking else "")),
                        owner=(", which belongs to " + ", ".join(lacking["capabilities"][:MAX_NAMED])
                               if lacking["capabilities"] else "")))
            if item.get("build") is not None:
                # A file of a compiled language: what it needs of a removed capability showed when it was built.
                refused[path] = [OUT_OF_SCOPE, prompts.render(
                    "test_designer.feedback.scope.fails_without_removed_capabilities.compiled",
                    build=_build_note(item["build"], path)) + " " + what]
                continue
            refused[path] = [OUT_OF_SCOPE, prompts.render(
                "test_designer.feedback.scope.fails_without_removed_capabilities",
                cases=(": " + ", ".join(cases[:MAX_NAMED]) + (" and %d more" % (len(cases) - MAX_NAMED)
                                                             if len(cases) > MAX_NAMED else "") if cases else ""))
                + " " + what]
        return refused
    return trial


def _performance_designed(measured, unmeasured, rejected=0, claims=None, commands=None):
    """What a design in a job with performance acceptance on says of its performance files
    (``measured``: design_tests'; ``unmeasured``: the leaves that get none and why): the keys of
    designed-tests.json and the sentence of the design's event. ({}, "") for a job without it,
    whose design fills nothing in.

    ``claims`` (a job of scope "declared": the owner's claims, each with ``reason`` where the
    job knows why it has no benchmark; None under "leaves"): the record and the sentence then
    speak by claim. ``performance_claims`` counts the claims and the measured ones (a benchmark
    of an accepted file was timed for it, or the command claim it names ran on the original), and
    gives the others by id with why. ``commands``: the job's command claims as its contract lists
    them, for the claims that name one. The sentence says the two kinds of measured claim apart:
    the files it speaks of measure the first kind alone."""
    if "files" not in measured:
        return {}, ""
    from . import performance
    files = measured["files"]
    criteria = [sum(1 for case in item["cases"] if case.get("criterion", True)) for item in files]
    declined = measured["declined"]
    if claims is not None:
        # Each claim as the contract will list it (performance.claims_ended), so that the record and the
        # event give the contract's reason: the benchmark's own where a file of the claim was accepted and
        # its function could not be timed, else the design's.
        ended = performance.claims_ended(claims, [case for item in files for case in item["cases"]], commands or ())
        without = _claims_without(ended)
        # A claim that names a command claim is measured by that command and by no file of the design. Before, the
        # sentence counted it among the claims of the accepted files ("2 benchmark files ... for 6 of the 7 claims",
        # where three of the six were measured by commands).
        by_command = sum(1 for row in ended if row["status"] == "measured" and row.get("way") == performance.WAYS[1])
        refused = measured.get("refused", 0)
        record = {"performance": [{"path": item["path"], "capability": item["capability"], "kind": item["kind"],
                                   "check": item["check"]["name"], "functions": len(item["cases"]), "criteria": count,
                                   "device": item.get("device") or "cpu",
                                   "claims": sorted({case["claim"] for case in item["cases"] if case.get("claim")}),
                                   **({"language": performance._spoken(item)} if performance._spoken(item) else {})}
                                  for item, count in zip(files, criteria)],
                  "performance_claims": {"claims": len(claims), "measured": len(claims) - len(without),
                                         "not_measured": without, **({"beyond_max_benchmarks": refused} if refused else {})},
                  # The trials of benchmark files that could not run, with what was said: the event names the kinds.
                  **({"performance_trials_unavailable": measured["unavailable"]} if measured.get("unavailable") else {}),
                  # What the executor said of each batch of GPU files that was given no GPU (its cause and sentence):
                  # a partition that lets no job run long enough reads apart from a queue that gave none.
                  **({"performance_gpu_not_had": measured["gpu_not_had"]} if measured.get("gpu_not_had") else {}),
                  **({"performance_declined": [{"capability": leaf, "reason": reason} for leaf, reason in declined.items()]}
                     if declined else {})}
        if not claims:  # the project declares no performance: said once, where the job decided it
            return record, ""
        return record, (f" Accepted {len(files)} benchmark files with {sum(criteria)} criteria for "
                        f"{len(claims) - len(without) - by_command} of the project's {len(claims)} performance claims; "
                        + (f"{by_command} more {'is' if by_command == 1 else 'are'} measured by the project's own "
                           "benchmark commands; " if by_command else "")
                        + f"{rejected} performance files rejected."
                        + (f" {refused} benchmark functions were refused because the job has its most timed functions."
                           if refused else "")
                        + (f" {len(measured['unavailable'])} trials of benchmark files could not run ("
                           + ", ".join(sorted({item["type"] for item in measured["unavailable"]}))
                           + "); designed-tests.json keeps what was said." if measured.get("unavailable") else "")
                        + (" Not measured: " + ", ".join(f"{name} ({reason})" for name, reason in list(without.items())[:20])
                           + (f" and {len(without) - 20} more" if len(without) > 20 else "") + "." if without else ""))
    record = {"performance": [{"path": item["path"], "capability": item["capability"], "kind": item["kind"],
                               "check": item["check"]["name"], "functions": len(item["cases"]), "criteria": count,
                               **({"language": performance._spoken(item)} if performance._spoken(item) else {})}
                              for item, count in zip(files, criteria)],
              **({"performance_declined": [{"capability": leaf, "reason": reason} for leaf, reason in declined.items()]}
                 if declined else {}),
              **({"performance_not_designed": dict(sorted(unmeasured.items()))} if unmeasured else {})}
    return record, (f" Accepted {len(files)} performance files with {sum(criteria)} criteria for "
                    f"{len({item['capability'] for item in files})} leaves; {rejected} performance files rejected."
                    + (f" The designers of {len(declined)} leaves found no work worth measuring." if declined else "")
                    + (f" {len(unmeasured)} selected leaves get no performance file (kept as the original's, no "
                       "source of their own that a benchmark is designed for, exempted or internal)." if unmeasured else ""))


def _claims_without(rows):
    """{claim id: reason} for the claims of ``rows`` (a contract's ``claims``, or performance.claims_ended)
    that are not measured."""
    return {row["id"]: row["reason"] for row in rows if row["status"] == "not_measured"}


def _frozen_commands(config, plan, job_dir, original, settings):
    """The command claims of the job's manifest (performance_commands) as its performance contract
    lists them: {"rows", "place"}, None for a job whose manifest declares none.

    The call that finds none of them run yet runs each on the original, ``repeats`` times, where
    the job's comparisons will run, within the time of the design step
    (performance_commands.freeze): a number whose repeats are steady becomes a criterion, and one
    event says how each claim ended. A later call, also the one that takes the design again after
    it did not end, takes them from the contract: the original's runs are paid once. A freeze that
    could not run leaves every claim ``trial_unavailable`` and says so; only a stop of the worker
    and the loss of the compute node a pair's main job is bound to go up, as from a trial of
    designed files.

    The original's side is lent what the job's baseline recorded of the entries its preparation
    left beside the source (job_tools.verify._lent reads the same record for a comparison): a
    command that needs a file a build generated runs at the freeze as it will in every comparison.
    A claim whose build is the job's preparation recipes (performance_commands.PREPARE) is given
    them with the job's own placeholders replaced; ``{worktree}`` stays, for the tree a step runs in."""
    from . import check_executor, performance, performance_commands
    declared = performance.commands(config)
    if not declared or not performance.measures(config):  # the draft job of a pair measures nothing: its main job does
        return None
    try:
        held = performance.contract(job_dir) or {}
    except ValueError:
        held = {}
    if held.get("commands") and all(row.get("reason") != "freeze_not_run" for row in held["commands"]):
        return {"rows": held["commands"], "place": held.get("commands_place")}
    recipes = None
    if any(command.get("build") == performance_commands.PREPARE for command in declared) and config.get("prepare_checks"):
        recipes = checks_api._checks(_replace(copy.deepcopy(config["prepare_checks"]), {
            "job_dir": str(job_dir), "plan_path": str(Path(job_dir) / "plan.json"),
            "baseline_path": str(Path(job_dir) / "baseline.json")}))
    rows = performance_commands.pending(declared, plan["manifest"], settings["tolerance_percent"], original, recipes=recipes)
    try:
        lent = _read(Path(job_dir) / "baseline-result.json").get("prepared")
    except (OSError, ValueError, AttributeError):
        lent = None
    runs = sum(row["repeats"] for row in rows)
    _event(job_dir, "baseline", f"Running the project's own benchmark commands on the original to freeze their "
           f"numbers as performance criteria: {len(rows)} command claims, {runs} runs.",
           event_codes=["performance_commands_freezing"])
    try:
        found = performance_commands.freeze(original, plan["git_head"], rows, settings, _design_window(config)[1],
                                            prepared=lent)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as error:
        if isinstance(error, WORKER_STOPS) or (
                isinstance(error, check_executor.CheckExecutorUnavailable) and check_executor.bound(config)):
            raise
        found = {"rows": [performance_commands.frozen(row, {"reason": "trial_unavailable"}) for row in rows], "place": None}
        _event(job_dir, "baseline", "The project's benchmark commands could not be run on the original, so none of "
               "their numbers is a performance criterion: " + type(error).__name__,
               event_codes=["performance_commands_not_frozen"])
        return found
    numbers = [(row, number) for row in found["rows"] for number in row["numbers"]]
    said = []
    for row, number in numbers:
        if number["criterion"]:
            continue
        name, why = row["id"] + "." + number["name"], number.get("reason")
        said.append(
            f"{name} is not stable enough to be a criterion (its repeats on the original differ by "
            f"{number.get('spread_percent')}%, more than the {number['max_spread_percent']:g}% allowed)"
            if why == "not_stable" else
            f"{name} was not found in the command's output (the job's performance contract keeps the output's tail)"
            if why == "number_not_found" else
            f"{name} was not measured: the build of its command did not pass on the original (the job's performance "
            "contract keeps the step, its exit code and the output's tail)"
            if why == "build_failed_on_original" else f"{name} is no criterion ({why})")
    _event(job_dir, "baseline", f"{sum(1 for _, number in numbers if number['criterion'])} of the {len(numbers)} numbers "
           f"of the project's {len(found['rows'])} benchmark commands are performance criteria: their repeats on the "
           "original are steady." + (" " + "; ".join(said[:20]) + "." if said else ""),
           event_codes=["performance_commands_frozen"])
    return found


def _contract_ways(job_dir):
    """{claim id: its row} of the job's performance contract as an earlier design call wrote it, for the claims
    whose row says a way; {} for a job without a contract, with one that cannot be read, or of rows without."""
    from . import performance
    try:
        frozen = performance.contract(job_dir)
    except (OSError, ValueError):
        return {}
    rows = (frozen or {}).get("claims")
    return {row["id"]: row for row in rows if row.get("way") in performance.WAYS} if isinstance(rows, list) else {}


def _way(said, unmeasured):
    """The way of a claim that names no command, in the contract a design call writes: ``said`` is what was
    said of it before (the submission's row, or an earlier contract's; None for none), ``unmeasured`` whether
    the plan as it stands gives it no benchmark. "designed" where the claim was said to be designed, whatever
    the plan says now, and where the plan gives it a benchmark; "none" where it was said to get none and gets
    none, and for a claim nothing was said of that gets none."""
    from . import performance
    if said is not None and said.get("way") == performance.WAYS[0]:
        return performance.WAYS[0]
    return performance.WAYS[2 if unmeasured else 0]


def _undesigned(job_dir):
    """Whether the job's performance contract was written before a design of its benchmark files ended
    (performance.undesigned). False for a job without a contract and for a file that is none."""
    from . import performance
    try:
        return performance.undesigned(performance.contract(job_dir))
    except (OSError, ValueError):
        return False


def _migration_ended(counts):
    """How the original tests given to the leaves' designers ended (``counts``: _settle_migration),
    as the sentence of the design's event. Every number is a part of the first, the tests to
    migrate: the three states add up to it, and what is said of the unverified ones is a part
    of them. (Before, the sentence set the states of all tests beside the number that had been
    handed out, which read as "of 156, 23 + 47 + 168".) The tests that belong to no selected
    leaf are no part of it: the step says them in an event of their own when it starts."""
    why = [f"{number} {text}" for number, text in (
        (counts.get("internal_clock_unattempted", 0), "were set aside unread for the clock inside the project they "
                                                      "depend on, as the owner's setting says"),
        (counts["unverifiable"], "could not be checked where a designer runs or assert on a docstring"),
        (counts["exclusions_dropped"], "were left out by their designer and not taken as left out"),
        (counts["not_given"], "were never given to a designer")) if number]
    return (f" Of {counts['total']} original tests to migrate, {counts['migrated']} are migrated, "
            f"{counts['excluded']} left out with a reason and {counts['unverified']} stay unverified"
            + ("; of those, " + (", ".join(why[:-1]) + " and " + why[-1] if len(why) > 1 else why[0]) if why else "") + ".")


PENDING_DESIGNS = "design-pending.json"  # in a job directory before its seal: the designs no capture has settled
PENDING_BASE = "design-base-plan.json"  # beside it: the job's plan before the first of them


def _pending_designs(job_dir):
    """The designs a job committed on its original since its last captured baseline, oldest first,
    each as its step recorded it (_freeze_designed_tests' ``committed``, with ``call``: the place of
    its record among the job's design calls); [] when no design waits for a capture. A job keeps
    them only between a design and the capture that follows it: that capture settles them (the
    baseline holds their tests) or drops them (_drop_designs), and removes the record."""
    path = Path(job_dir) / PENDING_DESIGNS
    return _read(path)["designs"] if path.is_file() else []


def _pend_design(job_dir, plan, committed):
    """Keep on record that the design call that just wrote its record committed ``committed``
    (_freeze_designed_tests) on top of ``plan``, the plan the job was on: for the capture that
    follows (_pending_designs). The plan before the first such design is kept beside the record,
    byte for byte: it is the plan the job returns to when that capture cannot be kept."""
    job_dir = Path(job_dir)
    designs = _pending_designs(job_dir)
    if not designs:
        _save(job_dir / PENDING_BASE, plan)
    _save(job_dir / PENDING_DESIGNS, {"schema_version": 1, "designs": [
        *designs, {**committed, "call": len(_design_calls(job_dir)) - 1}]})


def _settle_designs(job_dir):
    """Forget the designs that waited for a capture (_pending_designs): the baseline that was
    captured holds their tests, or they were dropped."""
    for name in (PENDING_DESIGNS, PENDING_BASE):
        (Path(job_dir) / name).unlink(missing_ok=True)


# Why designed files are taken out again after the capture that followed them (the first reason of their
# rejections, round "baseline", and the code of the job's event): with them committed on the original, a
# retained check of the project's own that passed there before them fails (_designs_break).
BREAKS_CHECK = "breaks_retained_check"
BREAK_EVENT = "designed_tests_break_check"
MAX_BREAK_LINES = 8  # lines of a failing check's output that a rejection keeps of one designed file
MAX_BREAK_LINE = 300  # characters of each
MAX_BREAK_OUTPUT = 200_000  # characters of a failing check's output, from its end, that are read for file names


def _designs_break(job_dir, baseline):
    """The retained checks that the designed files a job committed since its last captured baseline
    (_pending_designs) broke on the original: ``{check: what its run said}`` for every check the
    plan before those designs retains that passed in the capture before them
    (``baseline-result.json``, which the capture after a design replaces only when it is kept) and
    failed in the capture with them (``baseline``: that capture's). {} where there is none, and
    where the two captures cannot be held against each other.

    Such a check is one that reads files it is not told to leave out: a type check, a lint, a build,
    a run of the whole suite. A designed file passes the gates of its design in the form its runner
    takes (vitest takes the types out of a TypeScript file) and can fail one of these. The check
    then fails on the original, where it is called a failure the original had before (it is no
    criterion for any candidate from then on) although the job itself put the cause there: in one
    job a single designed file that did not type-check left every comparison unverified.

    Failed means that the run ended and failed, in every run the capture made of it: a check whose
    runs of that capture disagreed (repair_policy.unstable_checks) broke by nothing that is known,
    one that could not start or ran out of time gave no verdict, and one that was unstable in the
    capture before is no criterion there either."""
    job_dir = Path(job_dir)
    try:
        earlier = _read(job_dir / "baseline-result.json")
        if not _pending_designs(job_dir):
            return {}
        before, after = (checks_api._load_baseline(Path(found["original_baseline_path"])) for found in (earlier, baseline))
        retained = {check["name"] for check in _read(job_dir / PENDING_BASE)["checks"]["retained"]}
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    passed = {result.get("name") for result in before["results"] if isinstance(result, dict)
              and result.get("status") == "passed" and result.get("exit_code") == 0}
    doubtful = set().union(*unstable_checks(before["results"], before.get("issues") or []),
                           *unstable_checks(after["results"], after.get("issues") or []))
    return {result["name"]: "\n".join(str(result.get(key) or "") for key in ("stdout", "stderr"))[-MAX_BREAK_OUTPUT:]
            for result in after["results"] if isinstance(result, dict) and result.get("name") in retained & passed - doubtful
            and result.get("status") == "failed" and type(result.get("exit_code")) is int}


def _break_lines(output, path):
    """The lines of a failing check's ``output`` that name the designed file ``path``, as a rejection
    keeps them: MAX_BREAK_LINES at most, each without control characters and cut at MAX_BREAK_LINE."""
    found = []
    for line in output.splitlines():
        if path in line and len(found) < MAX_BREAK_LINES:
            found.append("".join(char if char.isprintable() else " " for char in line).strip()[:MAX_BREAK_LINE])
    return found


# Why designed files are taken out again after the capture that followed them, the second cause: with every
# designed file committed on the original, a designed file's own check did not pass there, or not the same way
# in every run (_designs_fail). The trial of its design had passed it. A job that widens tries a round's files as
# their designers end and no longer runs the accepted ones once more together as committed (leaf_test_design.
# design_tests' ``together``), and no trial of any job runs a file in the original's worktree: this capture is
# the first run that does. The codes of the rejection are the trial's own (leaf_test_validity.test_problems).
FAILS_EVENT = "designed_tests_fail_baseline"  # the code of the job's event, and the ``reason`` of what the capture dropped
NOT_PASSING, NOT_REPEATED = "not_passing_on_original", "not_repeated_identically"
# In PENDING_DESIGNS once the capture's question was asked of these designs (files went for it, or files that ran
# out of their time wait for the capture made once more): no later capture of these designs asks it again, but
# for those files, which the record names with the capture they ran out of time in.
FAILING_DROPPED, TIMED_OUT_ONCE = "failing_dropped", "timed_out_once"


def _designs_fail(job_dir, baseline):
    """The designed checks a job committed since its last captured baseline (_pending_designs: its
    accepted files and its pinned ones) that did not pass stably in the capture with them
    (``baseline``: that capture's), as ``(failed, slow)``. ``failed``: ``{check: {"ended",
    "result"}}`` (``result``: the check's result in that capture), the files that go now.
    ``slow``: the checks that ran out of their time in this capture and are asked once more
    before they count. ({}, []) where there is none.

    How the capture's own record says each (the results of the sealed baseline), these three
    and no other:

    - ``failed``: the run ended and failed (repair_policy.observed_failure), a file of a compiled
      language also where its build did not pass (verification.build_outcome);
    - ``varied``: it passed, and a repeated run of the capture ended otherwise, or printed
      something else where the check compares what it prints, as a scenario file's does
      (repair_policy.unstable_checks; ``printed`` then says which of the two);
    - ``timed_out``: the run, the build of such a file, or a repeated run of a check that passed,
      ran out of its time.

    Such a check is no criterion for any candidate from then on (failed_on_original,
    flaky_on_original, an output that is no oracle) and leaves the original's baseline unverified,
    so that no delivery on it is a success, although the job itself put the check there.

    A file that goes is gone for good: it is asked once, and no designer is asked for its leaf
    again. So nothing is taken for the file's failure that the machine may have caused, in
    whichever run of the check it happened:

    - A run that gave no verdict for a reason that is not the file's is none of the three, and
      the capture's own rules for such a row hold as they did before this end. That is a run
      that a stopping signal ended on both of its starts (check_executor.stopped_twice: it reads
      like a failure, and whoever asks whether a check failed asks this first); one that could
      not be started (``execution_failed``), also a compiled file whose toolchain is not where
      this capture's checks ran (its build ``unavailable``); and a check that never ran
      (``not_run``: its batch got no GPU). These three give no verdict for the first run of the
      check and for each repeated run alike: a row that passed and whose repeated run ended so
      did not vary (the record of a repeated run keeps how it ended, and the mark of a run that
      was stopped), that run is left out of the comparison, and where no repeated run with a
      verdict is left the file stays. Of a first run two more ends take nothing out: one that
      broke a runtime rule or printed more than its limit, and a row without a status. A
      REPEATED run that broke a runtime rule or printed more than its limit is a verdict (the
      file did something else that time), and the check varied.
    - Time is asked twice. One run over the limit says little of a file: a compute node that has
      not read the project's files takes most of a minute longer for a first run, and a capture
      that runs one check at a time makes one run of each. A file that ran out of its time (and
      one whose repeated run did, which is a time-out and no difference between runs) is not
      taken out by this capture. It is named in ``slow``, the record of the waiting designs keeps
      it (TIMED_OUT_ONCE, with the capture it was seen in), and the capture is made once more
      with it. That capture is the first verdict the job has of the file (the one before gave
      none), so the file is asked everything there: it goes for whichever of the three ends it
      shows, ``failed`` and ``varied`` as well as a second ``timed_out``, and stays where it
      passes. The files that do not wait are not asked of that capture. A row there that says
      ``timed_out`` is of a run of the file alone, in every kind of capture: with one worker
      every run is, and a capture that runs wider asks the tree, alone, of a check that did not
      pass in its copy.

    Nor is it a check that passed and repeated and is no valid test of its leaf (it was not
    reproduced in an export, or its leaf's knockout did not make it fail): that is the leaf's
    coverage, which every capture says, and the check is a criterion.

    Nothing is asked again of a capture that was asked: this capture is the one on record (a
    call that was stopped after it kept the capture), or the question was asked since these
    designs began to wait (FAILING_DROPPED: it is asked once, and the job goes on with what the
    capture that follows says, but for the files that wait for time). And nothing where the
    records cannot be read."""
    from .check_executor import stopped_twice
    from .repair_policy import observed_failure
    job_dir = Path(job_dir)
    try:
        pending = _read(job_dir / PENDING_DESIGNS)
        designs = pending["designs"]
        waiting = pending.get(TIMED_OUT_ONCE) if isinstance(pending.get(TIMED_OUT_ONCE), dict) else {}
        asked = pending.get(FAILING_DROPPED) is True
        if not designs or (asked and not waiting.get("checks")):
            return {}, []
        record = job_dir / "baseline-result.json"
        if record.is_file() and _read(record).get("original_baseline_path") == baseline["original_baseline_path"]:
            return {}, []
        after = checks_api._load_baseline(Path(baseline["original_baseline_path"]))
        calls = _design_calls(job_dir)
        names = {item["check"] for design in designs for key in ("accepted", "pinned")
                 for item in calls[design["call"]].get(key) or ()}
        results = [result for result in after["results"] if isinstance(result, dict) and result.get("name") in names]
        unstable, flaky = unstable_checks(after["results"], after.get("issues") or [])
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return {}, []

    def ended(result):
        """How the designed check of ``result`` ended, or None where it passed stably or gave no verdict."""
        name, status, built = result["name"], result.get("status"), checks_api.build_outcome(result)
        if stopped_twice(result) or built == "unavailable":
            return None  # another process stopped it twice, or the toolchain is not there: no verdict on the file
        if status == "passed" and result.get("exit_code") == 0:
            if name not in flaky and name not in unstable:
                return None
            stability = result.get("stability") if isinstance(result.get("stability"), dict) else {}
            repeats = [run for run in stability.get("repeats") or () if isinstance(run, dict) and run.get("differs")]
            if not repeats:  # a record that names no repeated run (it kept the issue alone): it varied
                return {"ended": "varied", "printed": name not in flaky}
            # Of the repeated runs that differed: one that gave no verdict is left out of the comparison, by the
            # ends that give none for a first run. It was stopped twice by a signal; it could not be started
            # (``execution_failed``, which is also the run of a compiled file whose toolchain is not there); or it
            # never ran (``not_run``: for want of its GPU). One that ran out of its time is a time-out. Only what
            # is left is a run that showed something else, and a repeated run that broke a runtime rule or
            # printed more than its limit is such a run: the file did something else that time.
            told = [run for run in repeats
                    if not stopped_twice(run) and run.get("status") not in ("execution_failed", "not_run")]
            if [run for run in told if run.get("status") != "timed_out"]:
                return {"ended": "varied", "printed": name not in flaky}
            return {"ended": "timed_out"} if told else None
        if status == "timed_out" or built == "timed_out":
            return {"ended": "timed_out"}
        return {"ended": "failed"} if observed_failure(result) else None
    found = {result["name"]: {**how, "result": result} for result in results for how in [ended(result)] if how}
    slow = sorted(name for name, how in found.items() if how["ended"] == "timed_out")
    if waiting.get("checks"):
        # The capture that was made once more for the files that ran out of their time: only they are asked,
        # and for everything, since no capture gave a verdict of them before (one that fails there and stayed
        # would be in the sealed contract as a check that no capture ever saw pass). The same capture again (a
        # call that was stopped before it made another) says nothing new of them: they wait on.
        if waiting.get("baseline") == baseline["original_baseline_path"]:
            return {}, sorted(set(waiting["checks"]) & names)
        return {name: found[name] for name in waiting["checks"] if name in found}, []
    return {name: how for name, how in found.items() if how["ended"] != "timed_out"}, slow


def _await_time(job_dir, baseline, slow):
    """Keep on record that the designed checks ``slow`` ran out of their time in the capture
    ``baseline`` and are asked once more by the capture that is made again with them
    (_designs_fail), and say it in an event where no file went with them (``_drop_failing`` says
    it otherwise). The question of the capture is asked from here on only of them
    (FAILING_DROPPED). Without any (``slow`` empty): none waits any more, the capture that was made
    once more for them has been asked, and the record says so."""
    path = Path(job_dir) / PENDING_DESIGNS
    if not path.is_file():
        return
    pending = _read(path)
    first = not (isinstance(pending.get(TIMED_OUT_ONCE), dict) and pending[TIMED_OUT_ONCE].get("checks"))
    if not slow:
        # None waits (any more): the capture that was made once more for them has been asked.
        if TIMED_OUT_ONCE in pending:
            _save(path, {key: value for key, value in pending.items() if key != TIMED_OUT_ONCE})
        return
    _save(path, {**pending, FAILING_DROPPED: True, TIMED_OUT_ONCE: {
        "baseline": baseline["original_baseline_path"], "checks": sorted(slow)}})
    if first:
        _event(job_dir, "baseline", "In the capture that followed the design, in the original's worktree with every "
               "designed file committed there, " + _files(len(slow), "designed file") + " ran out of "
               + ("its" if len(slow) == 1 else "their") + " time. One run over the limit takes no file out: a compute "
               "node that has not read the project's files takes longer for a first run, and a file that goes is gone "
               "for good. The baseline is captured once more with every designed file, and a file that does not pass "
               "there either is taken out then.", event_codes=[FAILS_EVENT])


def _files(count, noun):
    """``count`` of ``noun``, in the singular for one."""
    return f"{count} {noun}" + ("" if count == 1 else "s")


def _failed_in_capture(job_dir):
    """The leaves of which a designed file was taken out again because its own check did not pass
    in the capture after its design (_drop_failing), as ``{leaf: code}``: NOT_PASSING where a file of
    the leaf failed or ran out of time there, else NOT_REPEATED (one that varied). Read from the
    rejections of round "baseline" that say how the file ended (``ended``), in the job's record of
    its design calls; {} where there is none, and where the record cannot be read.

    For the settling of what a job cannot verify (untested.causes). Before the capture took such
    a file out, its check stayed in the baseline as one that did not pass on the original, and a
    leaf without a valid test that had such a check was the environment's: kept as the original's
    code, with the advice to repair the environment and run again. The check is gone now, and the
    leaf is settled as it was: by what its file showed, not as a leaf that nothing was designed
    for, which the policy drop leaves out of the edition."""
    try:
        calls = _design_calls(job_dir)
    except (OSError, ValueError, KeyError, TypeError):
        return {}
    found = {}
    for record in calls:
        for item in record.get("rejected") or () if isinstance(record, dict) else ():
            if isinstance(item, dict) and item.get("round") == "baseline" and item.get("ended") in (
                    "failed", "timed_out", "varied") and isinstance(item.get("capability"), str):
                if found.get(item["capability"]) != NOT_PASSING:
                    found[item["capability"]] = NOT_REPEATED if item["ended"] == "varied" else NOT_PASSING
    return found


def _commit_again(tree, commit, paths):
    """Commit ``paths`` on ``tree``'s HEAD as ``commit`` holds them: the same bytes and the same
    modes, taken from that commit by Git. (Read as text and written again, a file loses its
    carriage returns, and a performance file then no longer has the digest that the job's
    performance contract keeps of it: nothing is measured against a contract whose files changed.)"""
    from .leaf_test_design import _git as committing
    # (Literal paths: Git reads a path as a pattern otherwise, and a directory named with brackets would bring
    # back a file of another path that the pattern matches.)
    committing(tree, "--literal-pathspecs", "checkout", commit, "--", *paths)
    committing(tree, "commit", "--quiet", "--no-verify", "-m", "Add designed leaf tests")


def _take_out(config, job_dir, original, designed, goes, why, **marks):
    """Take some of the designed files that wait for a capture (_pending_designs) out again and keep
    the others: ``goes(test)`` says which, of each design's committed files. ``designed`` is the
    plan the job is on, which holds their checks. As (the plan the job is on then, how many
    designed files stay, how many went, how many performance files stay).

    The files that stay are committed anew on the commit the job had before the designs, each as
    the designed commit holds it, byte for byte and with its mode (_commit_again), and their checks
    are the plan's again in the order they had. The performance files of those designs stay with
    them: they are committed anew in the same way, a count file's check is the plan's again, and
    the job's performance contract, which names the commit that holds its files, names the new one
    (nothing else of it changes: what it measured was the original's source and these files, and
    its digests of them hold at the new commit).

    The record of each design call lists what went among its rejections (round "baseline";
    ``why(test)`` gives the reasons, or a mapping with ``reasons`` and what else the rejection
    keeps), the original tests a file that went stood for are unverified again, and a leaf of
    which no file is left has no place of its own any more. The designs that stay wait for the
    capture that follows, as before: the plan before them is the same. ``marks``: what the record
    of the waiting designs says from here on, beside that the capture's question was asked where it
    said so."""
    from . import original_checks, performance
    from .leaf_test_design import _with_tests
    job_dir = Path(job_dir)
    designs, base = _pending_designs(job_dir), _read(job_dir / PENDING_BASE)
    by_name = {check["name"]: check for check in designed["manifest"]["checks"]}
    calls = _design_calls(job_dir)
    timed_in = any(design.get("performance") for design in designs)
    # Read before anything changes: a contract that cannot be read stops the call with the designs as they were.
    contract = performance.contract(job_dir) if timed_in else None
    kept, timed = [], []  # the files that stay, in the order of their checks in the plan: each design's tests, then its count files
    for design in designs:
        record = calls[design["call"]]
        names = {item["path"]: item["check"] for key in ("accepted", "pinned") for item in record.get(key) or ()}
        for test in design["accepted"]:
            if not goes(test):
                kept.append({**test, "check": by_name[names[test["path"]]]})
        for item in record.get("performance") or ():
            # A benchmark file is no check of the plan; a count file is one (marked there as it was).
            timed.append({"path": item["path"], "capability": item["capability"],
                          **({"check": by_name[item["check"]]} if item.get("kind") == "count" else {})})
            kept.append(timed[-1])
    held = _text_git(original, "rev-parse", "HEAD")  # the commit that holds the designed files as they were committed
    _rewind_original(original, base["git_head"])
    if kept:
        _commit_again(original, held, [file["path"] for file in kept])
    plan = _replan(config, original, _with_tests(base["manifest"], [file for file in kept if "check" in file], original),
                   like=base)
    if contract is not None:
        performance.write_contract(job_dir, {**contract, "original_git_head": plan["git_head"]})
    gone, bare = 0, set()
    for design in designs:
        record = calls[design["call"]]
        lost = [test for test in design["accepted"] if goes(test)]
        paths = {test["path"] for test in lost}
        told = [(test, why(test)) for test in lost]
        record["rejected"] = [*record["rejected"], *({"round": "baseline", "capability": test["capability"],
                                                      "path": test["path"],
                                                      **(said if isinstance(said, dict) else {"reasons": said}),
                                                      **({"scenario": True} if test.get("scenario") else {})}
                                                     for test, said in told)]
        for key in ("accepted", "pinned"):
            if key in record:
                record[key] = [item for item in record[key] if item["path"] not in paths]
        if not record.get("pinned"):
            record.pop("pinned", None)
        if design["migrate"]:
            # The original tests a file that went stood for are unverified again; the counts are as they stand now.
            for key in sorted({key for test in lost for key in test.get("migrates", ())}):
                with contextlib.suppress(OSError, ValueError):
                    original_checks.settle(job_dir, plan, key, "unverified")
            if record.get("migration"):
                record["migration"] = {**record["migration"], **_migration_counts(
                    job_dir, plan, [key for keys in design["migrate"].values() for key in keys])}
        design["accepted"] = [test for test in design["accepted"] if test["path"] not in paths]
        bare.update(test["capability"] for test in lost)
        gone += len(lost)
    # A leaf of which no designed file is left, in any of the designs, has no place of its own any more.
    bare -= {file["capability"] for file in kept}
    for design in designs:
        record = calls[design["call"]]
        if record.get("places"):
            record["places"] = {leaf: place for leaf, place in record["places"].items() if leaf not in bare}
            if not record["places"]:
                del record["places"]
    _save_design(job_dir, calls[:-1], calls[-1], plan, _migration_targets(job_dir, plan))
    # The designs that stay wait for the capture that follows, as before: the plan before them is the same.
    # That the capture's question was asked stays said; which files waited for time does not (a drop in the
    # capture made once more ends the waiting of every file, and a drop beside files that wait names them anew).
    said = _read(job_dir / PENDING_DESIGNS) if (job_dir / PENDING_DESIGNS).is_file() else {}
    _save(job_dir / PENDING_DESIGNS, {"schema_version": 1, "designs": designs,
                                      **({FAILING_DROPPED: True} if said.get(FAILING_DROPPED) is True else {}), **marks})
    return plan, len(kept) - len(timed), gone, len(timed)


def _drop_failing(config, job_dir, original, designed, failed, slow=(), baseline=None):
    """What follows when designed files did not pass stably in the capture that followed their
    design (``failed``: _designs_fail's; ``designed``: the plan the job is on, which holds their
    checks): those files are taken out again, as (the plan the job is on then, what was dropped).

    Those files alone. Each is a check of its own, and what this capture showed is said of each
    by its own result: a file of the same leaf that passed and repeated stays, and the leaf stays
    tested where that file is a valid test of it. (A file that breaks a check of the project is
    another matter: that check's output need not name every file at fault, so a leaf's files go
    together there, _drop_breaking.) The performance files of the designs are not asked about and
    stay (_take_out). A leaf that is left without a valid test is settled as it was before this
    end existed, when the failing check stayed in the baseline: as a leaf whose check does not pass
    on the original, which is the environment's and is kept as the original's code
    (_failed_in_capture, untested.causes), never left out as a leaf that nothing was designed for.

    The files that stay are captured once more, and that capture is not asked again
    (FAILING_DROPPED): a designed check that does not pass there stays as the baseline finds it.
    Where no file of the designs is left at all, the job is back on the plan it had before them
    (_drop_designs). The record of each design call lists what went among its rejections (round
    "baseline", with the trial's code for it, NOT_PASSING for a file that failed or ran out of time
    and NOT_REPEATED for one that varied; ``ended``, _designs_fail's word for how it ended, with
    ``printed`` where a repeated run printed something else; what the capture showed; and, where
    the harness kept any, what the failing run reported: ``failure``, leaf_test_design._failure),
    and one event says it (FAILS_EVENT). ``ended`` is what tells these rejections from every other
    of that round: the settling of what the job cannot verify reads it (_failed_in_capture), and a
    pair's record of what its gates lost to time (job_tools.pair).

    ``slow`` (with ``baseline``, the capture's): the designed checks that ran out of their time
    in this capture and are asked once more (_designs_fail). Their files stay, the record of the
    waiting designs names them, and the event says so.

    What was dropped is counted: ``{"tests", "performance", "kept", "reason"}``, ``reason`` being
    FAILS_EVENT, by which the result of the capture tells this cause from the others
    (job_tools.freeze.DROPPED_FOR)."""
    from .leaf_test_design import _failure
    job_dir = Path(job_dir)
    designs, calls = _pending_designs(job_dir), _design_calls(job_dir)
    checks = {item["path"]: item["check"] for design in designs for key in ("accepted", "pinned")
              for item in calls[design["call"]].get(key) or ()}
    files = [test for design in designs for test in design["accepted"]]
    lost = [test for test in files if checks.get(test["path"]) in failed]
    timed = sum(len(calls[design["call"]].get("performance") or ()) for design in designs)

    def why(test):
        found = failed[checks[test["path"]]]
        result = found["result"]
        said = ("this file's check failed (exit code %s)" % result.get("exit_code") if found["ended"] == "failed" else
                "this file's check ran out of its time" if found["ended"] == "timed_out" else
                "this file's check passed, and a repeated run of it "
                + ("printed something else" if found.get("printed") else "did not end the same way"))
        code = NOT_REPEATED if found["ended"] == "varied" else NOT_PASSING
        reported = _failure(result) if found["ended"] == "failed" else None
        return {"reasons": [code, "In the capture that followed the design, in the original's worktree with every "
                            "designed file committed there, " + said + ". The trial of its design had passed the file, and "
                            "no round follows a capture: the file is taken out again."],
                "ended": found["ended"], **({"printed": True} if found.get("printed") else {}),
                **({"failure": reported} if reported else {})}
    ended = [failed[checks[test["path"]]]["ended"] for test in lost]
    parts = ", ".join(f"{ended.count(kind)} {words}" for kind, words in (
        ("failed", "failed"), ("timed_out", "ran out of time"), ("varied", "did not repeat the same way"))
        if ended.count(kind))

    number = _files
    # What becomes of a leaf that is left without a valid test (untested.decide, freeze.settle_untested).
    settled = ("read by the job's settling of what it cannot verify as a leaf whose check does not pass on the original, "
               "which it keeps as the original's code. Where the owner's policy is to rewrite what nothing verifies, or "
               "the job has settled already, the leaf stays an author's and has no valid test.")
    waits = {TIMED_OUT_ONCE: {"baseline": baseline["original_baseline_path"], "checks": sorted(slow)}} if slow else {}
    opening = ("In the capture that followed the design, in the original's worktree with every designed file committed "
               "there, ")
    reason = (" Such a check would stay in the baseline as one that the original itself does not pass: a criterion for "
              "no candidate, and a baseline that no delivery succeeds on.")
    if len(lost) == len(files) and not timed:
        plan, dropped = _drop_designs(config, job_dir, original, None, why=why, code=FAILS_EVENT, said=(
            opening + "none of the {lost} passed as the trial of its design had found it (" + parts + ")." + reason
            + " None is kept: the original is back at the commit the job had before them, its baseline is the one "
            "from before, and the leaves stand without a designed test. A leaf that is left without a valid test is "
            + settled))
        return plan, {**dropped, "reason": FAILS_EVENT}
    gone = {test["path"] for test in lost}
    plan, kept, count, timed = _take_out(config, job_dir, original, designed, lambda test: test["path"] in gone, why,
                                         **{FAILING_DROPPED: True, **waits})
    staying = ([number(kept, "other designed file")] if kept or not timed else []) + (
        [number(timed, "performance file")] if timed else [])
    one = kept + timed == 1
    _event(job_dir, "baseline",
           opening + f"{count} of the {number(len(files), 'designed file')} did not pass as the trial of "
           + ("its design had found it" if count == 1 else "their design had found them") + " (" + parts + ")." + reason
           + (" The job takes that file out again, it alone: the " if count == 1 else
              " The job takes those files out again, they alone: the ") + " and the ".join(staying)
           + (" stays" if one else " stay") + ", committed anew on the commit the job had before the design, and the "
           "baseline is captured once more with " + ("it" if one else "them") + ". That is done once: a designed file "
           "that does not pass in that capture stays as the baseline finds it."
           + (" But " + number(len(slow), "designed file") + " ran out of " + ("its" if len(slow) == 1 else "their")
              + " time in this capture and " + ("stays" if len(slow) == 1 else "stay") + ": one run over the limit takes "
              "no file out, and a file that does not pass in the capture made once more either is taken out then."
              if slow else "")
           + " A leaf that is left without a valid test is " + settled, event_codes=[FAILS_EVENT])
    return plan, {"tests": count, "performance": 0, "kept": kept, "reason": FAILS_EVENT}


def _drop_breaking(config, job_dir, original, designed, broke, whole=False):
    """What follows when designed files broke retained checks of the project on the original
    (``broke``: _designs_break's; ``designed``: the plan the job is on, which holds their checks):
    the files are taken out again, as (the plan the job is on then, what was dropped).

    Which files: those of the leaves whose designed files the output of the failing checks names
    (a type check names its file and line). A leaf's files go together, the named one and the
    others: the leaf then stands as a leaf without a designed test, which the owner's policy for
    what nothing verifies settles, and no half of a design stays behind that its reviewer read
    whole. The designed files of the other leaves are committed again on the commit the job had
    before the designs, their checks are the plan's again, and the capture that follows holds them
    to the same question: where a check still fails then, the caller drops the rest (``whole``).

    All of them (_drop_designs, as when the original changed under the capture) where it cannot
    be told: the output of a failing check names no designed file, or names files of every leaf;
    where a design also committed performance files (the job's performance contract names the
    commit, and is written again only for a design that goes whole); and where ``whole`` says so.
    The record of each design call lists what went among its rejections (round "baseline", with
    BREAKS_CHECK and what the check said of the file), and one event says it (BREAK_EVENT).

    What was dropped is counted: ``{"tests", "performance"}``, and ``kept`` with how many designed
    files stay where some do."""
    job_dir = Path(job_dir)
    designs = _pending_designs(job_dir)
    files = [test for design in designs for test in design["accepted"]]
    named = {test["path"]: [line for name in sorted(broke) for line in _break_lines(broke[name], test["path"])] for test in files}
    blamed = {test["capability"] for test in files if named[test["path"]]}
    checks = ", ".join(sorted(broke))

    def why(test):
        said = named.get(test["path"])
        return [BREAKS_CHECK, "With the designed files committed on the original, " + (
            "these checks of the project's own, which passed there before them, fail: " if len(broke) > 1 else
            "this check of the project's own, which passed there before them, fails: ") + checks + ". " + (
            "What was said of this file: " + " | ".join(said) if said else
            "The output names another designed file of this capability, and a capability's designed files go together."
            if test["capability"] in blamed else "The output names no designed file, so none of them is kept.")]
    # Why all of them go, where they do: the first of these that holds.
    cause = ("a check still fails without the files that were named" if whole else
             "what the failing checks said names none of the designed files" if not blamed else
             "one of the failing checks names none of the designed files" if not all(
                 any(name in output for name in named if named[name]) for output in broke.values()) else
             "the design also committed performance files, which go with its commit" if any(
                 design.get("performance") for design in designs) else
             "what the failing checks said names files of every leaf of the design" if all(
                 test["capability"] in blamed for test in files) else None)
    if cause is not None:
        plan, dropped = _drop_designs(config, job_dir, original, None, why=why, said=(
            f"With the designed files the job committed, {len(broke)} retained "
            + ("check" if len(broke) == 1 else "checks") + " of the project that passed on the original before them "
            + ("fails" if len(broke) == 1 else "fail") + " there. A designed file may not break a check of the project, and "
            + cause + ": none of the {lost} is kept. The original "
            "is back at the commit the job had before them, its baseline is the one from before, and the leaves stand "
            "without a designed test: the owner's policy for a capability that nothing verifies decides."))
        return plan, dropped
    plan, kept, gone, _ = _take_out(config, job_dir, original, designed, lambda test: test["capability"] in blamed,
                                    lambda test: {"reasons": why(test)})
    _event(job_dir, "baseline",
           f"With the designed files the job committed, {len(broke)} retained " + ("check" if len(broke) == 1 else "checks")
           + " of the project that passed on the original before them " + ("fails" if len(broke) == 1 else "fail")
           + " there. A designed file may not break a check of the project: what the failing checks said names designed "
           f"files of {len(blamed)} " + ("leaf" if len(blamed) == 1 else "leaves") + " (" + ", ".join(sorted(blamed)[:20])
           + (" and %d more" % (len(blamed) - 20) if len(blamed) > 20 else "") + f"), whose {gone} designed files are taken "
           f"out again. The {kept} designed files of the other leaves stay, committed anew on the commit the job had "
           "before the design, and the baseline is captured once more with them. A leaf whose files went stands without "
           "a designed test: the owner's policy for a capability that nothing verifies decides.", event_codes=[BREAK_EVENT])
    return plan, {"tests": gone, "performance": 0, "kept": kept}


def _drop_designs(config, job_dir, original, error, why=None, said=None, code=None):
    """What follows when the original's baseline with the designed tests cannot be kept (``error``:
    what it observed changed while their checks and the original's ran in the original's worktree,
    baseline_guard.OriginalChanged; a file one of them left there, above all). That baseline is
    evidence of nothing. So the job keeps none of the tests committed since its last captured
    baseline (_pending_designs), as if each had been rejected: the original's worktree returns to
    the commit of the plan the job was on before them (see _rewind_original, which also removes
    what they left), each design call's record in designed-tests.json lists its files among the
    rejections with why (round "baseline"), the original tests one of them stood for are
    unverified again, and the job goes on with the plan and the baseline it had: leaves without a
    valid test stay gaps.

    The performance files a job with performance acceptance on accepted in one of these designs
    were committed with the tests and go with the commit: the record no longer lists them
    (``performance_dropped`` counts them), and the contract is written again at the commit the job
    is back on, without them (also for a design that accepted none: the contract named the commit).

    Returns the plan the job is back on and what was dropped, counted: ``{"tests", "performance"}``.
    The caller makes that plan the job's again and seals the original's tree (job_tools.freeze).

    The same is done where the designs go for another cause, which then says why: ``why`` (a
    callable) gives the reasons of each file's rejection, and ``said`` the event's words, with
    ``{lost}`` where what was dropped is counted, under the code BREAK_EVENT (_drop_breaking: the
    designed files broke a retained check of the project) or under ``code`` (_drop_failing: none
    of them passed in the capture). ``why`` may give a mapping: ``reasons``, and what else the
    rejection keeps of the file."""
    from . import original_checks, performance
    job_dir = Path(job_dir)
    designs, plan = _pending_designs(job_dir), _read(job_dir / PENDING_BASE)
    _rewind_original(original, plan["git_head"])
    changed = ["original_changed_in_baseline",
               "The original's baseline with the accepted designed tests could not be kept: " + str(error)[:500]]
    calls, tests, timed = _design_calls(job_dir), 0, 0
    for design in designs:
        record, accepted = calls[design["call"]], design["accepted"]
        told = [(test, list(changed) if why is None else why(test)) for test in accepted]
        record["rejected"] = [*record["rejected"], *({"round": "baseline", "capability": test["capability"],
                                                      "path": test["path"],
                                                      **(given if isinstance(given, dict) else {"reasons": given}),
                                                      **({"scenario": True} if test.get("scenario") else {})}
                                                     for test, given in told)]
        record["accepted"] = []
        record.pop("pinned", None)
        files = record.pop("performance", None)
        if files:
            record["performance_dropped"] = len(files)
        if design["migrate"]:
            migrate = {leaf: [{"test": key} for key in keys] for leaf, keys in design["migrate"].items()}
            for key in sorted({key for test in accepted for key in test.get("migrates", ())}):
                with contextlib.suppress(OSError, ValueError):
                    original_checks.settle(job_dir, plan, key, "unverified")
            # The counts of the design as they stand now: what was given and why some stay unverified are as they were.
            record["migration"] = {
                **(record.get("migration") or _settle_migration(job_dir, plan, migrate, [], [], design["left_out"])),
                **_migration_counts(job_dir, plan, [key for keys in design["migrate"].values() for key in keys])}
        if design.get("performance"):
            # The commit is gone, and the contract named it: written again at the commit the job is back on.
            kept = design["performance"]
            try:  # the command claims went with no commit: the contract keeps what their freeze showed
                before = performance.contract(job_dir) or {}
            except ValueError:
                before = {}
            again = performance.build_contract(
                original, performance.settings(config), plan["git_head"], kept["place"], [], kept["leaves"],
                kept["seconds"],
                # The job's scope and, under "declared", its claims: none of them has a benchmark now.
                **{key: kept[key] for key in ("scope", "claims", "refused") if key in kept},
                **({"commands": before["commands"], "commands_place": before.get("commands_place")}
                   if before.get("commands") else {}))
            performance.write_contract(job_dir, again)
            if "performance_claims" in record:  # the record's count of the claims is the contract's again
                without = _claims_without(again["claims"])
                record["performance_claims"] = {**record["performance_claims"], "measured": len(again["claims"]) - len(without),
                                                "not_measured": without}
        tests, timed = tests + len(accepted), timed + len(files or ())
    _save_design(job_dir, calls[:-1], calls[-1], plan, _migration_targets(job_dir, plan))
    _settle_designs(job_dir)
    # What was dropped, the performance files said apart as every event of a design says them (a design may have
    # accepted them alone: "the 0 accepted designed tests" said nothing of what the job lost).
    lost = ([f"{tests} accepted designed tests"] if tests or not timed else []) + (
        [f"{timed} accepted performance files"] if timed else [])
    gone = (" The job's performance contract holds no file of this design any more, and no later design call "
            "writes performance files: these leaves have no performance criterion." if timed else "")
    if said is not None:
        _event(job_dir, "baseline", said.replace("{lost}", " and ".join(lost)) + gone,
               event_codes=[code or BREAK_EVENT])
        return plan, {"tests": tests, "performance": timed}
    _event(job_dir, "baseline", "The original's baseline with the " + " and ".join(lost) + " could "
           "not be kept: what it observed changed while they ran in the original's worktree. None of them is kept: "
           "the original is back at the commit the job had before them, and leaves without a valid test stay gaps."
           + gone, event_codes=["designed_tests_dropped"])
    return plan, {"tests": tests, "performance": timed}


def _migration_targets(job_dir, plan):
    """The original tests to migrate by the leaf whose designer gets them (leaf_test_design.migration_targets).
    Those whose capabilities are all outside the selection are settled here as set aside (excluded, see
    _settle_migration), whether or not tests are designed: before, only a design that ran set them aside,
    and a job that designed none (design or validation off, an unsafe baseline) counted them unverified."""
    if not plan["manifest"].get("original_checks"):
        return {}
    from .leaf_test_design import migration_targets
    migrate, retired = migration_targets(plan)
    if retired:
        _settle_migration(job_dir, plan, {}, retired, [], [])
    return migrate


def _settle_migration(job_dir, plan, migrate, retired, accepted, left_out, handed=None, not_migrated=(), unassigned=0,
                      parts=()):
    """Record how the original tests marked for migration ended (original_checks.settle), and return
    the counts. ``total``: the test functions to migrate that belong to a selected leaf. Of them,
    ``given`` were put before a designer (``handed``, design_tests' ``given``; all of them without
    it) and ``not_given`` were not (their session could not start in time). Of them again,
    ``migrated`` (an accepted or pinned file of the design stands for the test, named in the
    record by its check), ``excluded`` (its designer left it out, with the reason) and
    ``unverified`` (neither): these three add up to ``total``. ``internal_clock_unattempted``
    (only where there are any) counts the tests that the owner's setting settled before a designer
    read them, which are neither given nor not given. ``unverifiable`` and
    ``exclusions_dropped`` say why some of the unverified ones are (``not_migrated``,
    design_tests: the designer could not check the test where it runs; its exclusion was not
    taken: the reviewer refused or did not review it, or a file had stood for the test). ``unassigned`` is passed through: the tests that belong to no
    selected leaf, which are no part of ``total``.
    ``retired`` are tests whose capabilities are outside the selection: excluded for that.
    ``migrated_in_part`` (only where there are any) counts, among the migrated ones, the tests of
    which their designer left a part out (``parts``, design_tests': a part that checks internal
    state only, that runs only on a device that cannot be had, or that needs a capability the job
    leaves out): a file stands for the test,
    and nothing checks that part, so whoever reads how many tests are migrated reads how many
    of them are not migrated whole.

    A test function is one thing however many left-out checks name it: it was given once
    (migration_targets), one call settles it under every check that names it, and the counts
    are read back from the record itself (_migration_counts), so the job's event never says more
    than its record holds.

    A test the record cannot take (it does not hold the test, or cannot be written) stays as it
    was, unverified: the design is an enrichment, and what it could not record is never a reason
    to fail the job."""
    from . import original_checks

    def settle(key, state, **how):
        try:
            original_checks.settle(job_dir, plan, key, state, **how)
        except (OSError, ValueError):
            pass

    stands = {key: test["check"]["name"] for test in accepted for key in test.get("migrates", ())}
    reasons = {item["test"]: item["reason"] for item in left_out}
    functions = [item["test"] for items in migrate.values() for item in items]
    for key in functions:
        if key in stands:
            settle(key, "migrated", by=stands[key])
        elif key in reasons:
            settle(key, "excluded", reason=reasons[key])
    for key in retired:
        settle(key, "excluded", reason="Its capabilities are outside this job's selection.")
    given = len(functions) if handed is None else len(set(handed) & set(functions))
    said = [item["state"] for item in not_migrated if item["test"] in set(functions)]
    # The tests with an internal clock that the owner's setting settled before a designer read them
    # (leaf_test_design.CLOCK_SETTLED): given to nobody by that choice, so they are none of the tests that
    # were not given for want of time, and no exclusion that was dropped. Counted only where there are any.
    unread = said.count("internal_clock_unattempted")
    partly = len({item["test"] for item in parts} & set(stands) & set(functions))
    return {"total": len(functions), "given": given, "not_given": len(functions) - given - unread,
            **_migration_counts(job_dir, plan, functions),
            **({"migrated_in_part": partly} if partly else {}),
            "unverifiable": said.count("unverifiable"),
            "exclusions_dropped": len(said) - said.count("unverifiable") - unread,
            **({"internal_clock_unattempted": unread} if unread else {}),
            "unassigned": unassigned}


def _migration_states(job_dir, plan):
    """The state of every original test in the job's record of the original checks as stored
    (original_checks.states); {} when the record cannot be read."""
    from . import original_checks
    try:
        return original_checks.states(original_checks.stored(job_dir, plan))
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def _migration_counts(job_dir, plan, functions):
    """How the original tests ``functions`` (test ids) stand in the job's record of the original
    checks as stored (_migration_states): migrated, excluded and unverified (any other, or one
    the record does not hold)."""
    states = _migration_states(job_dir, plan)
    ended = [states.get(key, "unverified") for key in functions]
    return {"migrated": ended.count("migrated"), "excluded": ended.count("excluded"),
            "unverified": len(ended) - ended.count("migrated") - ended.count("excluded")}


def design_targets(config, job_dir, plan, baseline, tree=None):
    """What a design call that names no leaves would give designers now (_freeze_designed_tests takes
    its targets from here), read without settling or writing anything: ``missing``, the selected
    leaves the baseline leaves without a valid test, but for one that only awaits a knockout;
    ``covered``, the leaves that have their valid tests and get scenario files alone (the policy's
    scenarios "all"; a leaf gets them once); ``migrate``, {leaf: the original tests to migrate}
    (migration_targets; once a call ran, those still unverified: _open_migrations); and ``given``,
    the leaves earlier calls gave a designer. None for a job that designs no tests: its leaf test
    policy turns the design off, or its manifest has no knowledge library.

    A leaf the manifest carries for want of a valid test (capabilities.carried_without_test:
    ``carried``) is none of these: its owner said before the review that nothing can test it here,
    every candidate holds its files as the original's and no author writes them. One job gave such
    a capability designer sessions all the same, accepted a test file and a scenario file for it
    (31 cases) and then recorded both that it was carried for want of a valid test and that no leaf
    lacked one. A leaf the selected scope needs (the reason needed_by_scope) is none of these
    either: its owner kept it as the original's because what the scope selects needs it, and no
    author writes it (capabilities.carried_undesigned holds both kinds). A leaf carried by its
    owner's choice, or by its files alone, is a target as before.

    ``pending`` are the leaves a design since ``baseline`` was captured committed a test for
    (_pending_designs): the baseline is older than their tests, so it says nothing of what came of
    them, and they are no targets (``missing``) until the next capture says which of them still lack
    a valid test. Designs made in several calls so pay one capture. A leaf of such a call that got
    no file is as the baseline found it, and stays a target.

    ``unassessed`` are leaves of a compiled language that the job can build designed files for
    (leaf_test_validity.compiled_leaves; read from the plan alone, or with ``tree``, a tree of the
    plan's commit where the caller has one, as the design step reads it: the plan takes a Cargo.toml
    at the project's top for a crate, and one that is a workspace without a package gives no build
    shell) and whose tests the baseline found valid with no knockout of the leaf's code: without
    dynamic evidence (the coverage's finding selected_leaf_knockout_not_assessable: the project's own
    checks of the leaf pass, and no knockout can be applied under them), or by the weaker knockout
    alone (selected_leaf_validated_by_withheld_product: a check of it fails once what a preparation
    built from the leaf's files is withheld, which shows that it needs the built product and not that
    it would notice a wrong result of it). They are
    targets too, among ``missing``: a test of the leaf's own language is designed for each, which the
    knockout of that language can show to depend on the leaf, so that every leaf an author rewrites has
    a test with that evidence. Its own checks keep counting whatever the design gives. Once: a leaf an
    earlier call gave a designer is not asked again for this, and neither is one that is kept whole as
    the original's (capabilities.wholly_carried: no author writes it; a leaf the manifest carries with
    a reason is one of them), one a design since the baseline committed a test for, an internal
    capability of a graph contract or one its owner exempted from having a test. [] for a plan
    without such a leaf, whose targets are what they always were.

    The freeze steps, the advice and the controller's context ask it too
    (job_tools.freeze.undesigned): a call that names its leaves leaves the other targets for a
    later one, and what no call gave a designer before the seal no tool can design for after it."""
    policy = config.get("check_validation")
    if not policy or not policy["design"] or not isinstance(plan["manifest"].get("knowledge"), dict):
        return None
    from .leaf_coverage import awaiting_knockout
    from .leaf_test_design import migration_targets
    coverage = baseline.get("leaf_coverage", {})
    missing = sorted(set(coverage.get("missing", [])) - set(awaiting_knockout(coverage.get("why_missing", {}))))
    # The leaves that have their valid tests, where the owner wants scenario files for them too. Not every
    # selected leaf the baseline does not list as missing: an exempted one (the owner's coverage_exemptions, a
    # graph-contract manifest's internal capabilities) has no valid test, and was given a designer it is
    # charged for while the event said it had them.
    covered = sorted(coverage.get("valid", [])) if policy.get("scenarios") == "all" else []
    migrate = migration_targets(plan)[0] if plan["manifest"].get("original_checks") else {}
    earlier, given = _design_calls(job_dir), set()
    if earlier:  # a later call: what the earlier ones left open
        migrate = _open_migrations(job_dir, plan, migrate)
        given = {leaf for record in earlier for leaf in record.get("leaves") or ()}
        covered = [leaf for leaf in covered if leaf not in given]
    # A leaf waits for the capture when a design since the baseline committed a test for it: only the capture says
    # whether it still lacks a valid one. A leaf of such a call that got no file is as the baseline found it.
    pending = {test["capability"] for design in _pending_designs(job_dir) for test in design["accepted"]}
    from .capabilities import NEEDED_BY_SCOPE, carried_undesigned
    carried = carried_undesigned(plan["manifest"])
    for_scope = {entry["capability"] for entry in plan["manifest"].get("carried_capabilities") or ()
                 if entry.get("reason") == NEEDED_BY_SCOPE}
    missing = [leaf for leaf in missing if leaf not in pending and leaf not in carried]
    # The leaves of a compiled language whose tests are valid only without knockout evidence (see the docstring).
    from .leaf_test_design import compiled_started
    served = compiled_started(plan, tree)
    # Not the leaves of a language that an earlier call of this job found it cannot build designed files for
    # (the run before its sessions: the record's languages_not_designed): one answer for the whole job, and no
    # call tries that build again.
    fell = _fallen_before(job_dir)[0]
    served = {leaf: record for leaf, record in served.items() if record[0] not in fell}
    unassessed = []
    if served:
        from .capabilities import wholly_carried
        # (Among the warnings: the one finding a strict policy makes an issue is of the leaves without a valid test.)
        found = {leaf for finding in coverage.get("warnings") or ()
                 if isinstance(finding, dict) and finding.get("code") in UNEVIDENCED_FINDINGS
                 for leaf in finding.get("capabilities") or ()}
        kept_whole = wholly_carried(plan)  # (a leaf the manifest carries with a reason is one of them)
        # Nor a leaf nobody is asked a test of: an internal capability of a graph contract (the tests of the
        # external ones reach it), one its owner exempted.
        from . import graph_contract
        unasked = {item["capability"] for item in policy.get("coverage_exemptions", [])} | set(
            graph_contract.internal(plan.get("manifest")))
        unassessed = sorted(leaf for leaf in found & set(served) if leaf not in given and leaf not in pending
                            and leaf not in kept_whole and leaf not in unasked and leaf not in missing)
    return {"missing": sorted([*missing, *unassessed]) if unassessed else missing,
            "covered": [leaf for leaf in covered if leaf not in carried and leaf not in unassessed],
            "migrate": {leaf: items for leaf, items in migrate.items() if leaf not in carried},
            "given": given, "pending": pending, "carried": carried, "for_scope": for_scope, "unassessed": unassessed}


def _fallen_before(job_dir):
    """What the earlier design calls of the job found of its compiled leaves, from their records
    (designed-tests.json): ({language: the status of the run before its sessions}, for the languages
    no designed file of which could be built: languages_not_designed; {leaf: reason}, for the leaves
    of those calls that no file of their language was designed for: the leaves of such a language, and
    the leaves no knockout reaches: leaves_without_knockout). ({}, {}) before any call wrote a record.
    A job asks the build of a language once: what its first call found holds for the calls after it."""
    languages, leaves = {}, {}
    for record in _design_calls(job_dir):
        for language, entry in (record.get("languages_not_designed") or {}).items():
            if isinstance(entry, dict) and isinstance(entry.get("status"), str):
                languages.setdefault(language, entry["status"])
                leaves.update({leaf: entry["status"] for leaf in entry.get("leaves") or () if isinstance(leaf, str)})
        for leaf, entry in (record.get("leaves_without_knockout") or {}).items():
            if isinstance(entry, dict) and isinstance(entry.get("reason"), str):
                leaves.setdefault(leaf, entry["reason"])
    return languages, leaves


def _unreached_before(job_dir):
    """{leaf: {"language", "reason", "files" or "error"}} for the leaves of a compiled language that an
    earlier design call of the job designed no file of their language for because no knockout reaches their
    own source (the records' leaves_without_knockout). Among them are the leaves a call's first build of its
    tree settled (leaf_test_design.design_tests' ``unreached``: under a CMake shell the configured build says
    which source files it compiles): the calls after it ask in a tree that was not built, where the shell
    cannot say it, and read it here. {} before any call wrote a record."""
    found = {}
    for record in _design_calls(job_dir):
        for leaf, entry in (record.get("leaves_without_knockout") or {}).items():
            if isinstance(entry, dict) and isinstance(entry.get("reason"), str) and isinstance(entry.get("language"), str):
                found.setdefault(leaf, entry)
    return found


# The coverage's findings of a leaf whose valid tests no knockout of its code made valid (design_targets'
# ``unassessed``, for a leaf of a compiled language): nothing could be knocked out under them, or only what a
# preparation built from the leaf's files was withheld.
UNEVIDENCED_FINDINGS = ("selected_leaf_knockout_not_assessable", "selected_leaf_validated_by_withheld_product")


def _design_calls(job_dir):
    """The records of the job's design calls so far, oldest first, as designed-tests.json keeps them
    (_save_design): the file's own record for one call, its ``calls`` for more; [] before any."""
    path = Path(job_dir) / "designed-tests.json"
    if not path.is_file():
        return []
    saved = _read(path)
    return list(saved["calls"]) if isinstance(saved.get("calls"), list) else [saved]


def _untargeted(leaves, coverage, policy, given, offered, pending=(), carried=(), for_scope=(), unbuilt=()):
    """Why a design call gives none of ``leaves`` (selected leaves its caller named) a designer, as
    {reason: the leaves, sorted} (the owner's decision 68): ``coverage`` is the leaf coverage of the
    baseline the call designs from, ``given`` the leaves earlier calls gave a designer, ``offered``
    whether scenario files can be designed (a command that starts an interpreter runs a test file)
    and ``pending`` the leaves a design since that baseline committed a test for (design_targets),
    ``carried`` those the manifest carries with a reason that designs no tests
    (capabilities.carried_undesigned), ``for_scope`` those of them it carries because the
    selected scope needs them, and ``unbuilt`` the leaves of a compiled language that the plan read
    as designed for and that the tree does not serve, each with why ({leaf: reason}, or the leaves
    alone where the tree gives their language no build shell: _freeze_designed_tests).

    - carried_without_test: the manifest carries it for want of a valid test (its
      carried_capabilities, with a reason of capabilities.WITHOUT_TEST): no author writes it, and
      no test is designed for it;
    - carried_for_scope: the manifest keeps it as the original's because the selected scope needs
      it (the reason needed_by_scope): no author writes it, and no test is designed for it, which
      is its owner's scope and no want of a valid test;
    - awaiting_capture: a design made since the baseline was captured committed a test for it, and
      only the next capture says whether it still lacks a valid test (capture_baseline, then design);
    - awaiting_knockout: its test lacks only a knockout the baseline's budget never settled
      (leaf_coverage.awaiting_knockout): a capture with more time may make it valid, so no test is
      designed for it;
    - exempted: its owner exempted it from needing a valid test (or a graph contract reaches it
      through others);
    - no_build_shell: its source is of a compiled language and its tests are valid only without
      knockout evidence, for which the plan made it a target, and the tree gives that language no
      build shell (a Cargo.toml that is a workspace without a package of its own): no file of its
      language can be built, so it is what it was, a leaf with its valid tests;
    - knockout_units_missing, knockout_units_unavailable: such a leaf with a build shell, whose own
      source no knockout reaches (the shell builds none of its source files by itself; the toolkit
      cannot say which it builds): no file designed for it could be shown to enter it, so none is,
      and it is what it was (leaf_test_design.compiled_unreached);
    - toolchain_not_available, build_failed_on_original, shell_fails_in_edition, not_collected: such a
      leaf with a build shell, where no designed file of its language can be built in this job: the
      programs that build it are not there (leaf_test_design.compiled_untooled), or an earlier call's
      run before its sessions found so (the record's languages_not_designed);
    - designed_before: it has its valid tests, and an earlier call gave it a designer for scenario
      files (the policy's scenarios "all"), which a leaf gets once;
    - scenarios_not_offered: it has its valid tests and would get scenario files, which no command
      here can run;
    - has_valid_test: it has its valid tests, and no original test of it is left to migrate;
    - not_assessed: the baseline says nothing of it."""
    from .leaf_coverage import awaiting_knockout
    awaiting, scenarios = set(awaiting_knockout(coverage.get("why_missing") or {})), policy.get("scenarios") == "all"
    found = {}
    for leaf in sorted(leaves):
        if leaf in carried:
            why = "carried_for_scope" if leaf in for_scope else "carried_without_test"
        elif leaf in pending and leaf not in (coverage.get("valid") or ()) and leaf not in (coverage.get("exempted") or ()):
            why = "awaiting_capture"
        elif leaf in awaiting:
            why = "awaiting_knockout"
        elif leaf in (coverage.get("exempted") or ()):
            why = "exempted"
        elif leaf in unbuilt:
            why = unbuilt[leaf] if isinstance(unbuilt, dict) else "no_build_shell"
        elif leaf in (coverage.get("valid") or ()):
            why = ("designed_before" if scenarios and leaf in given else "scenarios_not_offered" if scenarios
                   and not offered else "has_valid_test")
        else:
            why = "not_assessed"
        found.setdefault(why, []).append(leaf)
    return found


def _open_migrations(job_dir, plan, migrate):
    """``migrate`` (_migration_targets) without the original tests an earlier design call settled
    (migrated by a designed check, or left out with a reason): what a later call still gives its
    designers, by leaf. A test the record cannot say is open."""
    from . import original_checks
    try:
        states = original_checks.states(original_checks.load(job_dir, plan))
    except (OSError, ValueError, KeyError, TypeError):
        states = {}
    still = {leaf: [item for item in items if states.get(item["test"], "unverified") == "unverified"]
             for leaf, items in migrate.items()}
    return {leaf: items for leaf, items in still.items() if items}


def _design_place(job_dir, job_id):
    """Where a design call keeps its sessions and its private tree, and the identity its checks are
    named by (leaf_test_design.design_tests takes six characters of it): design/ and the job's id for
    the job's first call, as always; design/call-<n> for its n-th, which a controller job may make
    before its seal, with the job id's head and n behind an "n", which no hexadecimal id holds, so no
    later check takes an earlier one's name. A call that stopped keeps its number: the next is n + 1."""
    first = Path(job_dir) / "design"
    if not first.exists():
        return first, job_id
    number = 2
    while (first / ("call-" + str(number))).exists():
        number += 1
    tag = "n" + str(number)
    return first / ("call-" + str(number)), str(job_id)[:max(0, 6 - len(tag))] + tag


def _design_reads(config, plan, policy, targets):
    """What every session of a design call reads through its job, for the keys of its sessions
    (design_sessions): the original's commit and how often its environment was prepared (a
    designer runs its drafts with the binaries the original's build left, which a preparation of
    the original between two attempts may have built anew), the plan's digest, the leaf test
    policy, the call's ``targets`` and the nanolize the job runs on. None where no digest can be
    made of the plan: the call's sessions then have no key, and none is taken over."""
    from .capability_verification import plan_digest
    from .job_tools import ledger
    try:
        return {"original": plan.get("git_head"), "plan": plan_digest(plan), "policy": policy,
                "original_environment": ledger.revisions(_progress(config))["original_environment_revision"],
                "runtime": _job_runtime(config), "targets": targets}
    except (TypeError, ValueError, AttributeError, OSError):
        return None


def _design_before(job_dir, directory):
    """The directories of the job's design calls before the one that works in ``directory``
    (_design_place), oldest first: design/, then design/call-<n>. A call that is taken again
    finds there, in those that did not end, the sessions it need not run (design_sessions)."""
    first, directory = Path(job_dir) / "design", Path(directory)
    if directory == first:
        return []
    return [first, *[first / ("call-" + str(number)) for number in range(2, int(directory.name.rsplit("-", 1)[1]))]]


def _save_design(job_dir, earlier, record, plan, migrate):
    """designed-tests.json for the job's design calls, ``record`` being the newest and ``earlier``
    the records of those before it (_design_calls). With one call it is that call's record, as it
    always was. Once a job designs again (a controller job, before its seal), ``calls`` holds every
    call's record in order, and the top holds what a reader of one record reads, over all of them:
    the accepted, pinned and rejected tests and the runner failures, the leaves given a designer, the
    refused files no designer was asked to correct (``unrevised``), what the one design of
    performance files left (``performance`` and its two companions, of a job with performance
    acceptance on, and ``performance_dropped`` when its files went with a baseline that could not be
    kept), and the migration's counts: ``total``, every original test to migrate
    (``migrate`` unfiltered); ``given``, by every call, so a test given twice counts twice;
    ``migrated``, ``excluded`` and ``unverified`` of all of them as the job's record of the original
    checks says now; ``unassigned``. Why a given test stays unverified (``not_migrated``) is kept
    for the tests that still are. What one call alone can say (not_given, unverifiable,
    exclusions_dropped) is in that call's record."""
    if not earlier:
        _save(Path(job_dir) / "designed-tests.json", record)
        return
    calls = [*earlier, record]
    merged = {"schema_version": 1, **{key: [item for each in calls for item in each.get(key) or []]
                                      for key in ("rejected", "runner_failures", "accepted")},
              "leaves": sorted({leaf for each in calls for leaf in each.get("leaves") or []})}
    # The refused files no designer was asked to correct, and what the job's one design of performance files left.
    for key in ("pinned", "unrevised", "migrated_in_part", "performance", "performance_declined"):
        items = [item for each in calls for item in each.get(key) or []]
        if items:
            merged[key] = items
    for each in calls:
        if each.get("performance_not_designed"):
            merged["performance_not_designed"] = each["performance_not_designed"]
        if each.get("places"):  # where a leaf's designed files stand, where not in the usual directory
            merged["places"] = {**merged.get("places", {}), **each["places"]}
    # The performance files a design lost with a baseline that could not be kept (_drop_design): no later call
    # writes them again, so the top says it as long as the job lives, and not one call's record alone.
    dropped = sum(each["performance_dropped"] for each in calls if type(each.get("performance_dropped")) is int)
    if dropped:
        merged["performance_dropped"] = dropped
    told = [each["migration"] for each in calls if each.get("migration")]
    if told:
        functions = [item["test"] for items in migrate.values() for item in items]
        partly = sum(each.get("migrated_in_part", 0) for each in told)
        merged["migration"] = {"total": len(functions), "given": sum(each.get("given", 0) for each in told),
                               **_migration_counts(job_dir, plan, functions),
                               **({"migrated_in_part": partly} if partly else {}),
                               "unassigned": max(each.get("unassigned", 0) for each in told)}
    # Why a test that was given stays unverified, of the tests that still are (a later call may have settled one).
    states = _migration_states(job_dir, plan)
    open_still = [item for each in calls for item in each.get("not_migrated") or []
                  if states.get(item.get("test"), "unverified") == "unverified"]
    if open_still:
        merged["not_migrated"] = open_still
    _save(Path(job_dir) / "designed-tests.json", {**merged, "calls": calls})


def _replan(config, worktree, manifest, like=None):
    """The plan of the job's selection for ``manifest`` on ``worktree``. ``like``: the plan in force
    of the same job, whose meaning of "carried" the new plan keeps (capabilities.carry_follows_selection):
    a job that was frozen while every carried file stayed in every candidate goes on so."""
    from .capabilities import carry_follows_selection
    selection = config["selection"]
    # With what the job settled for the capabilities it cannot verify here (untested.applied: files kept as
    # the original's, capabilities left out): part of every plan the job makes from then on, whichever
    # manifest it plans (with designed tests, an authorization's, the reviewed one again).
    from . import untested
    manifest, excluded = untested.applied(config, manifest, selection["excluded"])
    return plan_capabilities(worktree, manifest, retain_percent=selection["retain_percent"], locked=selection["locked"],
                             excluded=excluded, mode="rewrite", scope_policy="explicit",
                             _size_target_policy=config["size_target_policy"],
                             _carry_follows_selection=like is None or carry_follows_selection(like),
                             # And its cut: the scopes the job's authors wrote keep their files. A later plan
                             # states the rule and the limit of the plan in force, not this version's.
                             _says_cut=True if like is None else like.get("scopes") or False)


TEMPLATE_FORM = ('{"test_template": {"argv": ["python", "-m", "pytest", "{test_file}", "--junitxml={junit_path}"], '
                 '"env": {}}}')  # as docs/graph-rewrite.md gives it


def _unconfigured_leaf_steps(config, plan, policy, tree=None):
    """Why a job of a graph-contract manifest cannot design the tests its leaf test policy keeps on,
    as one sentence for its owner, or None. Such a job is refused when it is submitted: started, it
    would skip the step with one event (_leaf_runner, _freeze_designed_tests), and a leaf whose
    checks turn out invalid would get no test, which nobody saw before the job had ended. Two
    things can be missing: a runner for the test designers (the job's own runner serves only when
    it is codex), and a command that runs one designed test file (_test_template).

    None for a selection no capability of which holds source a job designs tests for
    (ecosystems.designable): its design has nothing to write, with a runner and a command or
    without, so neither is missing. Before, a project of another language was refused for the
    want of a pytest command that no test of it would ever have been run with.

    ``tree`` (the repository, where the caller has it): which leaves of a compiled language the job
    can build designed files for is then read with it (_apart), so that a project whose Cargo.toml
    is a workspace without a package of its own is not refused for a runner that no designer of its
    leaves would be started with.

    Whether the command for a pytest file is missing is asked of each selected capability by the
    language it is of (_pytest_asked), never of the Python files alone: a leaf of C, C++, Rust or Go
    source that holds a Python script beside its code is that language's, and no pytest file is
    designed for it, whether a designer of its language is started or not (the tree gives no shell,
    no knockout reaches its source, its toolchain is not there). One selection of C++ leaves was
    refused for a pytest command although each of its leaves had a build shell; and the refusal
    named no capability, so its owner could not see which one it was about. Where the selection
    holds leaves of a compiled language the sentence now names the capabilities the command is for."""
    from . import ecosystems
    kept = set(plan["selection"]["kept"])
    # The leaves of a compiled language that the job can build designed files for are asked for files of their
    # own language, with a command of that language, and so are the leaves of TypeScript and JavaScript source
    # that a retained check gives their runner's command (_apart): they need the designers' runner like any
    # leaf, and no command for a pytest file. What is asked of the one command is asked of the other
    # capabilities' source.
    served = set(_apart(plan, policy, tree))
    owned = [name for node in plan["capabilities"] if node["id"] in kept and node["id"] not in served
             for name in node.get("files") or ()]
    if not served and not ecosystems.designable(owned):
        return None
    python, compiled = _pytest_asked(plan, served)
    if not served and not python and not _designs_for(plan, policy, tree):
        # Source a job designs tests for, none of it Python, and no check that starts the runner such tests
        # run with (a project whose tests are jest's or mocha's, or run by a script), or an owner's command
        # that runs another runner's files: the design has no file it could run, as for a language without
        # designed tests, and nothing is missing that its owner could give in the form of a pytest command.
        # The readiness audit says that nothing is designed, and why (design_not_available).
        return None
    if policy["design"] and not policy["runner_argv"] and Path(config["runner_argv"][0]).name != "codex":
        return ("The leaf test policy keeps design on, and the test designers have no runner: the job's runner is "
                "not codex, so give check_validation runner_argv (the command of those sessions), or turn the "
                "design off with check_validation design false" + _compiled_asked_said(plan, tree))
    if not python:
        return None  # no selected capability's designed tests are pytest files: no pytest command is missing
    if policy["design"] and _test_template(plan, policy) is None:
        return ("The leaf test policy keeps design on, and nothing says how to run one designed test file: the "
                "selection retains no pytest check, so give check_validation test_template, as in " + TEMPLATE_FORM
                + " with the interpreter that has the project's test dependencies, or turn the design off with "
                "check_validation design false" + (_pytest_asked_said(python) if compiled else ""))
    return None


def _pytest_asked(plan, served=()):
    """(the selected capabilities whose designed tests are pytest files, as {id: its Python files}, the
    selected leaves of a compiled language): what _unconfigured_leaf_steps asks a pytest command for.

    A capability's designed tests are pytest files where it holds Python source, is not asked with a
    command of its own (``served``: _apart) and is no leaf of a compiled language. A leaf's language is
    what leaf_test_validity.leaf_languages says of the files it alone owns, the one place that says it:
    a leaf of C++ sources with a generator script beside them is C++'s once the manifest names the build
    shell, and its script makes no test of it a pytest file. The question is asked leaf by leaf, of the
    selection and never of the repository: Python files of capabilities the selection leaves out, and of
    no capability, are not read at all.

    A leaf of TypeScript or JavaScript source is asked as it always was (its files count as they are):
    what such a selection is refused for did not change with the compiled languages."""
    from . import ecosystems, languages
    from .leaf_test_validity import leaf_languages
    kept = set(plan["selection"]["kept"])
    compiled = {leaf for leaf, language in leaf_languages(plan).items()
                if language and any(languages.generator(language, kind) == "compiled" for kind in languages.KINDS)}
    python = {node["id"]: ecosystems.source_files(node.get("files") or (), ecosystems.PYTHON)
              for node in plan["capabilities"]
              if node["id"] in kept and node["id"] not in served and node["id"] not in compiled}
    return {leaf: files for leaf, files in python.items() if files}, compiled


def _pytest_asked_said(python):
    """What the refusal for a missing pytest command adds in a selection that holds leaves of a compiled
    language: which capabilities the command is for and which file makes each one Python's, so that the
    owner of a selection of C++ leaves sees why a pytest command is asked at all."""
    from .execution_readiness import _listed
    named = ["%s (%s)" % (leaf, files[0] + ("" if len(files) == 1 else " and %d more" % (len(files) - 1)))
             for leaf, files in sorted(python.items())]
    return (". The command is for the selection's %d %s whose designed tests are pytest files, named here with "
            "%s Python source: %s. Such a capability holds Python source, is no leaf of C, C++, Rust or Go source "
            "and is given no test runner's command by a retained check; a leaf with Python source is of another "
            "language only where less than a tenth of what nanolize reads as source among the files it alone owns "
            "is Python and the rest is TypeScript or JavaScript, or C, C++, Rust or Go that the manifest names a "
            "build shell for "
            "(build_shells). The selection's leaves of C, C++, Rust or Go source that the job designs files of "
            "their own language for need no such command; any other leaf of such source that holds no TypeScript "
            "or JavaScript source is asked for pytest files once the job has that command"
            % (len(named), "capability" if len(named) == 1 else "capabilities",
               "its" if len(named) == 1 else "their", _listed(named)))


def _compiled_asked_said(plan, tree=None):
    """What a refusal for a missing designers' runner adds where the selection holds leaves of a compiled
    language that a designer of that language is started for (leaf_test_design.compiled_started): which
    capabilities, of which language, and why the job designs for them; "" for a selection without one.
    A project of such a language was not refused before a job designed for it, so the sentence says
    what the designers are needed for."""
    from .execution_readiness import _BUILD_SHELLS, _listed
    from .leaf_test_design import compiled_started
    try:
        started = compiled_started(plan, tree)
    except (OSError, ValueError, RuntimeError):
        started = compiled_started(plan)
    by_language = {}
    for leaf, record in sorted(started.items()):
        by_language.setdefault(record[0], []).append(leaf)
    if not by_language:
        return ""
    return (". The designers are needed for " + "; ".join(
        "the selection's %d capabilities of %s source (%s)" % (len(leaves), _BUILD_SHELLS.get(language, (language,))[0],
                                                                _listed(leaves))
        for language, leaves in sorted(by_language.items()))
        + ": the job has a build shell for that language" + (" and its toolchain is on this job's PATH" if tree is not None else "")
        + ", so it designs test files of that language for them")


def _designs_for(plan, policy=None, tree=None):
    """Whether the design of a job on ``plan`` has a selected capability to ask (_asked_by_design)."""
    return bool(_asked_by_design(plan, policy, tree))


def _asked_by_design(plan, policy=None, tree=None):
    """The selected capabilities with files that the design of a job on ``plan`` asks for tests, by id:
    those whose source is of the ecosystem that the command for one designed test file (_test_template)
    runs test files of (leaf_test_design.asked: a leaf is asked for tests of its own ecosystem alone).
    None of them where there is no such command. In a selection of Python and TypeScript capabilities
    with a pytest command and no check that starts the TypeScript leaves' runner these are the Python
    ones: the others get no designer, whatever the design writes for the rest.

    And the selected leaves that are asked with a command of their own (_apart): those of a compiled
    language that the job can build designed files for (leaf_test_validity.compiled_leaves, read from
    the plan alone, or with ``tree`` where the caller has the repository), each asked for files of its
    own language with a command of that language and by
    no design of pytest or vitest files, and those of TypeScript and JavaScript source that a retained
    check gives their runner's command (_own_templates), with the one command or without it."""
    from .leaf_test_design import asked, designed_for
    served = _apart(plan, policy, tree)  # and the leaves asked with a command of their own that is not the one command
    template = _test_template(plan, policy)
    if template is None:
        return served
    kept, written = set(plan["selection"]["kept"]), designed_for(template)
    return served | frozenset(node["id"] for node in plan["capabilities"] if node["id"] in kept and node.get("files")
                              and node["id"] not in served and asked(node["files"], written))


def _no_test_template(plan, tree=None):
    """What a design step says where nothing says how to run one designed test file (_test_template is
    None), as the start of its event. For a selection with Python source it is what it always was. For one
    of ES modules alone it names what was looked for: a retained check that starts the ecosystem's test
    runner, and where one starts it through a launcher, the installed runner in a lent dependency directory.

    The leaves of a compiled language that the job can build designed files for need no such command
    (leaf_test_validity.compiled_leaves): the sentence is about the source of the other selected
    capabilities, and says so where the selection holds such a leaf."""
    kept, served = set(plan["selection"]["kept"]), set(_apart(plan, tree=tree))
    owned = [name for node in plan["capabilities"] if node["id"] in kept and node["id"] not in served
             for name in node.get("files") or ()]
    if served:
        return _NO_TEMPLATE_BESIDE % _no_test_template_for(plan, owned)
    return _no_test_template_for(plan, owned)


# What _no_test_template says in a selection that holds leaves with a command of their own (%s: its sentence
# for the source of the other capabilities).
_NO_TEMPLATE_BESIDE = ("%s for the selected capabilities that have no command of their own language (a leaf of C/C++, "
                       "Rust or Go source that the job has a build shell for, and a leaf of TypeScript or JavaScript "
                       "source where a retained check starts its test runner, is asked for files of its own language)")


def _own_templates(plan, policy=None):
    """leaf -> the command for one designed test file of that leaf, for the selected leaves that are asked
    with a command of their own, which is not the one command (_test_template): the leaves of
    TypeScript and JavaScript source (leaf_test_validity.leaf_languages says "node": also a leaf with a
    script of Python beside such source) in a job whose one command runs pytest files or that has
    none. Their command is the vitest or Jest of the first retained check that starts one
    (leaf_test_design.designed_template), with that check's environment and time limit. A leaf is
    asked for test files of its own language: a selection that holds Python source no longer makes
    its TypeScript leaves leaves no test is designed for.

    Where the one command is that runner's already, only the leaves of such source that it would not
    ask (leaf_test_design.asked: one that also holds a Python file) are here, with that command. {}
    for a selection that holds no Python source (it is asked with its one command, also where its
    owner gave one of another runner), where no leaf is of such source, where no retained check
    starts the runner, and for a plan that names no selection: a job of one language designs with
    its one command, as it always did."""
    from . import ecosystems, languages
    from .leaf_test_design import asked, designed_for, designed_template
    from .leaf_test_validity import leaf_languages
    if not isinstance(plan.get("selection"), dict) or not plan.get("capabilities"):
        return {}
    kept = set(plan["selection"].get("kept") or ())
    if not ecosystems.has_python([name for node in plan["capabilities"] if node["id"] in kept
                                  for name in node.get("files") or ()]):
        return {}  # a selection without Python source has one command, its owner's or its runner's, as it always had
    leaves = [leaf for leaf, language in leaf_languages(plan).items() if language == languages.NODE]
    if not leaves:
        return {}
    template = _test_template(plan, policy)
    if template is not None and designed_for(template) != ecosystems.PYTHON:
        files = {node["id"]: node.get("files") or () for node in plan["capabilities"]}
        return {leaf: copy.deepcopy(template) for leaf in leaves if not asked(files.get(leaf, ()), designed_for(template))}
    retained = {check["name"] for check in plan["checks"]["retained"]}
    lent = plan["manifest"].get("dependency_directories") or ()
    found = next((made for check in plan["manifest"]["checks"]
                  if check["name"] in retained and (made := designed_template(check, lent)) is not None), None)
    return {leaf: copy.deepcopy(found) for leaf in leaves} if found is not None else {}


def _apart(plan, policy=None, tree=None):
    """The selected leaves that are asked for test files of their own language with a command of their
    own, whatever the one command for a designed test file runs: the leaves of a compiled language
    that a designer of their language is really started for (leaf_test_design.compiled_started) and the
    leaves _own_templates names.

    The first are read from the plan alone, as everything a plan is asked where nobody has its tree,
    or with ``tree`` (the repository, or a tree of the plan's commit), as the job's design step reads
    them. The two differ where the plan lists a package file at the project's top that gives no build
    shell: a Cargo.toml that is a workspace without a package of its own, a go.mod without a module
    line. Read from the plan such a project's leaves are designed for, and no designer is ever asked
    for one; so whoever has the tree gives it. With the tree the answer is the job's one answer: the
    tree gives the language a build shell, a knockout reaches the leaf's own source, and the programs
    that build the language are there for this job. A tree that cannot be read leaves the plan's answer."""
    from .leaf_test_design import compiled_started
    try:
        served = compiled_started(plan, tree)
    except (OSError, ValueError, RuntimeError):
        served = compiled_started(plan)
    return frozenset(served) | frozenset(_own_templates(plan, policy))


def _no_test_template_for(plan, owned):
    """_no_test_template for the source files ``owned`` of the selection of ``plan``."""
    from . import ecosystems
    from .leaf_test_design import unresolved
    from .leaf_test_design import designed_runners
    # Every runner whose files a job designs for this source: the ecosystem's default first (vitest, then Jest).
    runners = [runner for entry in ecosystems.ECOSYSTEMS.values()
               if entry.designs and entry.name != ecosystems.PYTHON and ecosystems.has_source(owned, entry.name)
               for runner in designed_runners(entry.name)]
    if ecosystems.has_python(owned) or not runners:
        return "No retained pytest check shows how to run one test file"
    retained = {check["name"] for check in plan["checks"]["retained"]}
    lent = plan["manifest"].get("dependency_directories") or ()
    through = [(check["name"], started) for check in plan["manifest"]["checks"]
               if check["name"] in retained and (started := unresolved(check, lent))]
    if through:
        return ("The retained check " + through[0][0] + " starts " + through[0][1] + " through a launcher, and no "
                "dependency directory the manifest lends holds the installed runner, so no command for one "
                "designed test file could be written from it")
    return ("No retained check starts " + "/".join(runners) + ", the runner of the test files a job designs for "
            "this selection's source, so nothing shows how to run one test file")


def _unverifiable(plan, policy, tree=None):
    """Why nothing could ever verify a rewrite of the selection ``plan``, as one sentence for its
    owner, or None. Such a job is refused when it is submitted: started, it would capture a
    baseline of no check, design no test and find that baseline unusable minutes later (no
    behavior contract), with at best a delivery that nothing verified.

    That is certain where the selection retains no check of any kind and no test can be designed
    for it: every selected capability with source of its own is one the test design gives no
    designer (an internal capability of a graph-contract manifest, whose behavior only the tests
    of external ones show, or one its owner exempted from coverage: ``policy``, the leaf test
    policy), and no original test waits to be migrated. A repository without tests whose modules
    list no ``__all__`` converts to exactly this: nothing shows a public surface, so every
    capability is internal.

    It is certain too for a manifest that declares no external contract, retains no check and
    cannot have the design run for it: no leaf test policy, the design off, no knowledge library
    (which only a manifest that was not converted can lack), or no command for one designed test
    file. Such a manifest has no internal capability to tell from an external one, so the rule
    above never applied to it, and a controller job of it started on an audit that only advises.

    And it is certain for a graph-contract manifest with a selected capability that could get a
    designed test, where the selection retains no check and the design does not run at all: the
    review has no leaf test policy, or its policy turns the design off. An owner may turn the
    design off on purpose, but then a check has to cover the selection.

    A selection that retains a check is not judged here, whatever the check covers, and neither is
    one whose design is on and lacks something to run with: that is _unconfigured_leaf_steps' to
    say."""
    if plan["checks"]["retained"]:
        return None
    from .graph_contract import enabled, internal
    from .leaf_test_validity import exempted
    kept = set(plan["selection"]["kept"])
    parents = {node.get("parent") for node in plan["capabilities"] if node["id"] in kept}
    leaves = {node["id"] for node in plan["capabilities"]
              if node["id"] in kept and node["files"] and node["id"] not in parents}
    if not leaves:
        return None
    if not enabled(plan["manifest"]):
        if (policy and policy["design"] and isinstance(plan["manifest"].get("knowledge"), dict)
                and _designs_for(plan, policy, tree)):  # a command, and a selected capability its design asks
            return None
        # The conversion reads Python and ES modules (graph_contract.EVIDENCE): it is no way out for another project.
        from . import ecosystems
        convert = (", or convert the manifest (nanolize contract-propose, MCP propose_contract), so that the tests "
                   "of its external capabilities are designed"
                   if any(name.endswith(".py") for name in plan["inventory"])
                   or ecosystems.has_source(plan["inventory"], ecosystems.NODE) else "")
        return ("Nothing would verify a rewrite of this selection: it retains no check, and no test can be "
                "designed for it (the manifest declares no external contract, and the test design has no leaf "
                "test policy that keeps it on, no knowledge library or no command for one designed test file). "
                "A job of it would find its baseline unusable and could at most deliver with gaps. Add a check "
                "that covers a selected capability (an output comparison written as a command)" + convert
                + ", then plan and start the review again")
    if leaves - {*exempted(policy), *internal(plan["manifest"])}:
        if policy and policy["design"]:
            return None
        return ("Nothing would verify a rewrite of this selection: it retains no check, and no test is designed "
                "for it, because the review has no leaf test policy or its policy turns the test design off. A "
                "job of it would find its baseline unusable and could at most deliver with gaps. Start the review "
                "with a leaf test policy that keeps the design on (check_validation, with a runner for the "
                "designers and a command for one designed test file), or add a check that covers a selected "
                "capability (an output comparison written as a command), then plan and start the review again")
    if policy and policy["design"] and plan["manifest"].get("original_checks"):
        from .leaf_test_design import migration_targets
        if migration_targets(plan)[0]:
            return None
    # The names a conversion can propose are of Python modules, and it reports them only where it finds any
    # (graph_contract.propose): the sentence does not promise the field.
    from . import ecosystems
    python = any(name.endswith(".py") for name in plan["inventory"])
    offered = ("; where a conversion finds names to propose without evidence, its report lists them under "
               "proposed_without_evidence, and converting again with accept_proposed, from either manifest, writes "
               "them" if python else "")
    # The entry a designed test enters through has the form of the capability's source (graph_contract.names,
    # es_names): the example is of the languages the selection's inventory holds. Before, a project of
    # TypeScript or JavaScript was given the Python form alone, which no design of vitest or Jest files reads.
    exported = "\"Export name of path/to/file.ts\""
    example = "\"Public callable pkg.name(arguments)\""
    template = ""
    if ecosystems.has_source(plan["inventory"], ecosystems.NODE):
        example = (example + " for Python source and " + exported + " for TypeScript or JavaScript source" if python
                   else exported)
        # An entry alone designs no vitest or Jest file here: the selection retains no check, so none starts the
        # runner, and the job has no command for a designed file unless its owner gives one. Before, the sentence
        # promised the tests for the entry alone; with it written the Submit passes and nothing is designed.
        # And the job looks for that runner in its tree and in the directories the manifest lends
        # (leaf_test_design.runner_absent): planning lends the Node environment's by itself only where a check of the
        # manifest runs with it (node_environment.lent_by_checks), which a manifest that reaches this refusal may not
        # have. Without them the job the remedy led to ended its design before a designer was asked.
        template = (" (for TypeScript or JavaScript source that also takes a check_validation test_template of the "
                    "runner the project has installed, vitest or Jest, since no retained check starts one, and in the "
                    "manifest the dependency_directories of the Node environment's receipt, which planning adds by "
                    "itself only where a check runs with that environment; where neither runner is installed no test "
                    "can be designed)")
    return ("Nothing would verify a rewrite of this selection: it retains no check, and no test can be designed "
            "for it, because every selected capability with source is internal or exempted from coverage (the "
            "test design writes tests for external capabilities only). A job of it would find its baseline "
            "unusable and could at most deliver with gaps. In the manifest, give the capabilities that users "
            "reach their public entries (interface entries such as " + example + ", with "
            "surface external" + offered + "), so that their tests "
            "are designed" + template + ", or add a check that covers a selected "
            "capability (an output comparison written as a command), then plan and start the review again")


def submission_refusals(config, plan, root=None):
    """Every sentence a Submit of the selection ``plan`` is refused with under the owner's job
    configuration ``config`` for a setting of the review or a lack of the manifest, in the order
    ExecutionController.submit says them (it raises the first). They are of this selection: one
    that retains a pytest check, or any check, is not refused for the first or the second. The test design that the leaf test
    policy keeps on and that could not run (_unconfigured_leaf_steps, for a graph-contract
    manifest), a selection that nothing could ever verify (_unverifiable), and performance
    acceptance that could not measure (_unconfigured_performance).

    None of them runs anything, so a review asks this for the selection it opens
    with when it starts (execution_server.start_execution_review) and says the sentences in its
    receipt: the owner corrects the review's settings or the manifest before anybody submits,
    where the refusal used to be seen only at the Submit. Of the tree (``root``: the repository,
    where the caller has it) one thing is read: whether the package file at its top gives a compiled
    language a build shell (_apart), which the plan's names alone cannot say."""
    from .graph_contract import enabled as graph_contract
    from .performance import enabled as performance_enabled
    policy = config.get("check_validation")
    found = [_unconfigured_leaf_steps(config, plan, policy, root) if policy and graph_contract(plan["manifest"]) else None,
             _unverifiable(plan, policy, root),
             # Whatever the manifest: a job that skipped the design, or could not start what it wrote, would
             # deliver as if its speed had been held.
             _unconfigured_performance(config, plan, policy) if performance_enabled(config) else None]
    return [sentence for sentence in found if sentence]


def _unconfigured_performance(config, plan, policy):
    """Why a job that has performance acceptance on could not get or start its benchmarks, as one
    sentence for its owner, or None. Such a job is refused when it is submitted, whatever its
    manifest: started, it would skip the design with one event (_leaf_runner,
    _freeze_designed_tests) and end with nothing measured. Its benchmarks are written by the
    test designers, who need a runner (the job's own serves only when it is codex). A benchmark
    file is no pytest file: it is started by the interpreter of the command that runs one designed
    test file (leaf_test_design.scenario_launch), so that command has to be there (_test_template)
    and has to start a Python interpreter. And the design runs only for a manifest with a knowledge
    library (_freeze_designed_tests: a designer is given its leaf's records), so a manifest without one
    gets no designer at all. ``policy`` is the job's leaf test policy: a review takes the setting
    only with the design on, so such a job has one.

    None also for a job that asks its designers for no benchmark, whatever they lack: under scope
    "declared" one whose project declares no performance, and one of whose claims none names a
    capability that can carry a benchmark in this selection (leaf_test_design.claim_targets; a
    claim that needs a GPU counts as one that can, since whether a GPU can be had is known only
    when the job runs). Nothing the designers could be given would make such a job measure
    anything: it says claim by claim why nothing was measured, or that nothing was declared, and
    is submitted wherever a job without the option is. Under scope "leaves" every job is held to
    this, as before."""
    from . import benchmark_generators, performance
    from .leaf_test_design import claim_targets, performance_targets
    if performance.scope(config) == "declared":
        targets = claim_targets(plan, policy or {}, performance.claims(config))
        if not targets[0]:
            return None
    else:
        targets = performance_targets(plan, policy or {})
    # Whether a target's benchmark files are started through the one command for a designed test file
    # (benchmark_generators: Python's are; a leaf of a compiled language needs none, its files are built and
    # run by its language's toolkit; nor does a leaf that is asked with a command of its own, under whose
    # test runner its benchmark files run), and whether a target is the native generator's, whose files that
    # command's Python interpreter starts. A job without any target is held to both as it always was.
    spoken, own = getattr(targets, "languages", {}), _own_templates(plan, policy) if targets[0] else {}
    commanded = not targets[0] or any(benchmark_generators.of(spoken.get(leaf)).needs_command and leaf not in own
                                      for leaf in targets[0])
    native = not targets[0] or any(benchmark_generators.of(spoken.get(leaf)).native for leaf in targets[0])
    if not policy or not policy["design"]:  # a configuration that was not made through a review
        return ("Performance acceptance is on, and the leaf test design, whose designers write its benchmarks, is "
                "off: give check_validation with design true, or turn performance off")
    if not policy["runner_argv"] and Path(config["runner_argv"][0]).name != "codex":
        return ("Performance acceptance is on, and the test designers, who write its benchmarks, have no runner: "
                "the job's runner is not codex, so give check_validation runner_argv (the command of those "
                "sessions), or turn performance off")
    from .leaf_test_design import scenario_launch
    template = _test_template(plan, policy) if commanded else None
    if commanded and template is None:
        return ("Performance acceptance is on, and nothing says how to run one designed file, so no benchmark "
                "file could be started: the selection retains no pytest check, so give check_validation "
                "test_template, as in " + TEMPLATE_FORM + " with the interpreter that has the project's test "
                "dependencies, or turn performance off")
    if native and scenario_launch(template) is None:
        return ("Performance acceptance is on, and the command that runs one designed test file does not start a "
                "Python interpreter (python -m pytest ...), so nothing says how to start a benchmark file: give "
                "check_validation test_template in that form, as in " + TEMPLATE_FORM + " with the interpreter "
                "that has the project's test dependencies, or turn performance off")
    if not isinstance(plan["manifest"].get("knowledge"), dict):
        return ("Performance acceptance is on, and the manifest has no knowledge library, without which no leaf "
                "test is designed and so no benchmark is written: give the manifest its knowledge "
                "(build_agent_knowledge), or turn performance off")
    return None


def _leaf_runner(config, job_dir):
    """The runner for the job's test designers and their reviewers: the policy's, else a fresh
    codex exec with the model the job's own codex runner pins; else None, after an event saying so (a
    job of a graph-contract manifest never gets here without one: _unconfigured_leaf_steps refuses it
    when it is submitted)."""
    from . import effort_runner
    argv = config["check_validation"]["runner_argv"]
    if not argv and Path(config["runner_argv"][0]).name != "codex":  # codex cannot run another runner's model
        _event(job_dir, "baseline", "Skipped: test designers need check_validation runner_argv "
               "when the job's runner is not codex.", event_codes=["leaf_runner_unconfigured"])
        return None
    return effort_runner.normalize_runner_config(
        {"runner_argv": argv} if argv else {"model": _runner_model(config["runner_argv"])})


def _leaf_session(runner, policy):
    """The leaf runner ``runner`` with the time one reviewer of designed tests may take in a job:
    leaf_test_design.SESSION_SECONDS, the runner's own limit when
    that is longer, and the owner's designer_seconds when that is longer still (an owner who gives
    a designer more time because the runner is slow means its other sessions too; one who gives it
    less shortens the designers alone). Every session is still bounded by its step's own deadline."""
    from .leaf_test_design import SESSION_SECONDS
    return {**runner, "run_timeout": max(runner["run_timeout"], SESSION_SECONDS,
                                         float((policy or {}).get("designer_seconds", 0)))}


def _design_window(config):
    """Until when leaf test design starts rounds, and when it ends (epoch seconds): a third and a
    half of the job's remaining time from now, so rewriting keeps the rest.

    The policy's budget_seconds does not bound it. That number is sized for running the retained
    checks (it still bounds each trial's knockouts), while designing takes a session for each leaf
    without a valid test and trials of what the sessions write: under it, a repository with many
    such leaves ended the step with every designed test dropped. The time between the two is for
    trying and reviewing what the last round wrote (leaf_test_design.design_tests).
    """
    now = time.time()
    remaining = max(0, _deadline(config) - now)
    return now + remaining / 3, now + remaining / 2


# The options of a retained pytest check that the command for one designed test file keeps
# (_test_template): the ones that say how tests run. PYTEST_RUN_VALUES take a value, given as the next
# argument, as --option=value, or written onto a short option (-n0, -pno:randomly, -Werror).
PYTEST_RUN_VALUES = frozenset({
    "-n", "--numprocesses", "--dist", "--maxprocesses", "-p", "-c", "--rootdir", "--confcutdir", "-o", "--override-ini",
    "-W", "--pythonwarnings", "--import-mode", "--timeout", "--capture"})
PYTEST_RUN_FLAGS = frozenset({"-s", "--strict-markers", "--strict-config", "--runxfail", "--no-cov"})
# Of the options that take their value as the next argument, the one whose value may be left out
# ("pytest --cov -n 0"): an option after it is not its value.
PYTEST_OPTIONAL_VALUES = frozenset({"--cov"})


def _reads_as_option(argument):
    """Whether pytest reads ``argument`` as an option where the value of the option before it would
    stand, as its argument parser decides it: it starts with a dash and is neither a dash alone, nor
    a negative number, nor text with a space in it. Such an argument is no option's value."""
    return (argument.startswith("-") and len(argument) > 1 and " " not in argument
            and not re.fullmatch(r"-\d+|-\d*\.\d+", argument))


def _pytest_run_options(arguments):
    """Of the ``arguments`` a retained check gives pytest, the options that say how tests run
    (PYTEST_RUN_VALUES with their values, PYTEST_RUN_FLAGS), in their order; one given twice is
    kept twice.

    Everything else is left out: what says which tests run (the targets, -k, -m, --deselect,
    --ignore), where reports go (--junitxml, of which the command gets its own, --cov, -q, -v,
    --tb), and every option this list does not know. An unknown option of a plugin that is written
    as two arguments (--reruns 3) cannot be told from a flag followed by a target, so keeping it
    could put the designed file in the place of its value, and every designed test would fail on
    the original.

    Nothing is kept that pytest does not read as that option:
    - The options end at "--": what follows is given as targets, also what is named like an
      option ("pytest -- -n0" names a directory -n0). "--" is no option's value either.
    - An option that takes its value as the next argument (verification.PYTEST_VALUE_OPTIONS and
      the kept ones) takes that argument with it, whatever it looks like: "-k -s" keeps no -s,
      "--timeout -1" keeps both. Only --cov, whose value may be left out, leaves an argument
      that reads as an option (_reads_as_option) to be read for itself.
    - A kept option is kept with its value or not at all. Where no argument follows, or one that
      can be no value (pytest reads an option there and refuses the command), both are left out.
    - Short options written together (-sv, -vn 0) are not taken apart: nothing of them is kept.
    """
    kept, position = [], 0
    while position < len(arguments) and arguments[position] != "--":
        argument = arguments[position]
        position += 1
        if argument in PYTEST_RUN_VALUES or argument in checks_api.PYTEST_VALUE_OPTIONS:
            value = arguments[position] if position < len(arguments) else "--"
            if value == "--" or argument in PYTEST_OPTIONAL_VALUES and _reads_as_option(value):
                continue  # it has no value: nothing is taken with it
            position += 1
            if argument in PYTEST_RUN_VALUES and not _reads_as_option(value):
                kept += [argument, value]
            continue
        # The option of an argument that carries its value: --option=value, or a short option's (-n0).
        option = argument.split("=", 1)[0] if argument.startswith("--") else argument[:2]
        if argument in PYTEST_RUN_FLAGS or option != argument and option in PYTEST_RUN_VALUES:
            kept.append(argument)
    return kept


def _test_template(plan, policy=None):
    """How the job runs one designed test file: the owner's test_template (``policy``), else the pytest
    program of its first retained pytest check (and where the selection retains none, the vitest of its
    first retained check that starts one: the files are then vitest files), with that check's environment, time limit and
    runtime audit (where the project's modules must be imported from): a designed test runs the
    same project with the same interpreter, so what the owner had audited for the retained check
    is audited for the designed ones too, and their results carry the same receipt. The check's
    pytest options that say how tests run are kept as well (_pytest_run_options: -n 0, -p
    no:cacheprovider, -W error, -o ...): a project whose tests need one needs it for a designed
    test too. Its targets, its selection and its report options are not."""
    if (policy or {}).get("test_template"):
        return copy.deepcopy(policy["test_template"])
    retained = {check["name"] for check in plan["checks"]["retained"]}
    for check in plan["manifest"]["checks"]:
        argv = check["argv"]
        position = checks_api.pytest_program(argv)
        if check["name"] in retained and position is not None:
            return {"argv": [*argv[:position + 1], *_pytest_run_options(argv[position + 1:]), "{test_file}",
                             "--junitxml={junit_path}"],
                    **{key: check[key] for key in ("env", "timeout", "runtime") if key in check}}
    # No pytest check, and no selected capability that holds Python source (one that does is asked for pytest
    # files and for nothing else, so for it the answer stays that nothing says how to run one): the test
    # runner of an ES-module project that a retained check starts, with that check's node and environment
    # (leaf_test_design.designed_template; a check that starts it through npx or a package manager is
    # resolved to the runner the lent node_modules holds).
    from . import ecosystems
    from .leaf_test_design import designed_template
    kept = set((plan.get("selection") or {}).get("kept") or ())
    if ecosystems.has_python([name for node in plan.get("capabilities") or () if node["id"] in kept
                              for name in node.get("files") or ()]):
        return None
    lent = plan["manifest"].get("dependency_directories") or ()
    return next((found for check in plan["manifest"]["checks"]
                 if check["name"] in retained and (found := designed_template(check, lent)) is not None), None)


def _pipeline(config):
    """Run the job's strategy over its tools until delivery (see job_runner and job_tools)."""
    from . import codex_boundary, confinement
    from .job_runner import run
    try:
        # For as long as the job runs here, this process's environment names what the job keeps
        # private (its state, the original checkout): a check it runs is kept from them, as its
        # runners' sessions are.
        trees = None
        # And what its manifest declares for its checks outside the repository: every check it runs has those
        # directories, each as its side's (check_sandbox.declaring).
        from . import check_sandbox
        with confinement.named(codex_boundary.private_paths(config)), check_sandbox.declaring(config):
            trees = confinement.scratch()  # where the job's checks make their temporary trees, made now
            run(config)
            from . import pair
            if pair.role(config) == "draft":
                # A draft job that is sealed as ready and does not say so (its worker died between the
                # seal and the record) says it now: its mainline was done at once.
                from .job_tools.pair import settle_draft
                settle_draft(config)
    finally:
        # However the launch ended, the allocation it kept for its next batch of checks goes now:
        # nothing follows from this process, and a node does not wait five minutes for nothing.
        try:
            from . import check_executor
            check_executor.release(config)
        except Exception:
            pass
        # And what the job's checks wrote into the manifest's cache directories (check_sandbox: the
        # original's side, which its captures share while the launch runs): the next launch fills it again.
        try:
            from . import check_sandbox
            check_sandbox.release((config.get("manifest") or {}).get("cache_directories"), config.get("job_id"))
        except Exception:
            pass
        # The empty directory of the job's temporary trees goes with the launch; the next one makes it again.
        confinement.release_scratch(trees)


def _export_delivery(config, commit, status):
    """Save the delivered commit's tree as a one-commit repository beside the original, once per job.

    Files are written byte for byte from the commit's tree (see write_commit_tree), and every
    Git submodule of the commit is an entry of the copy's commit too, at the same commit and with
    its empty directory, so that ``git submodule update --init`` works there as in a clone of the
    original (its ``.gitmodules`` is the original's, which every candidate holds). Built in a
    staging folder and renamed
    into place; the private export.json records it (or the failure, which never changes the
    job status). Nothing is pushed or made public.
    """
    job_dir, root = Path(config["job_dir"]), Path(config["root"])
    destination = checkout_root(root, config.get("project_subdir", "")).parent
    record_path = job_dir / "export.json"
    if record_path.is_file() and _read(record_path).get("status") == "saved":
        return  # Re-delivery and resume keep the one export.
    name = root.name + "-nanolized-" + time.strftime("%Y%m%d-%H%M%S")
    if (destination / name).exists():
        name += "-" + config["job_id"][:8]  # another delivery in the same second
    staging = destination / ("." + name + ".staging-" + uuid.uuid4().hex)
    try:
        staging.mkdir()
        delivered = job_dir / "worktree"
        write_commit_tree(delivered, commit, staging)
        _git(staging, "init", "--quiet", "--template=", "--initial-branch=main")
        _git(staging, "add", "--all", "--force")
        # On filesystems with core.filemode=false, Git stages new files without the executable bit.
        entries = _git(delivered, "ls-tree", "-r", "-z", "--full-tree", commit).stdout.split(b"\0")
        executable = []
        for entry in filter(None, entries):
            metadata, path = entry.split(b"\t", 1)
            mode, _, _ = metadata.split()
            if mode == b"100755":
                executable.append(path + b"\0")
        if executable:
            _git(staging, "update-index", "--chmod=+x", "-z", "--stdin", input_data=b"".join(executable))
        for path, pinned in sorted(submodule_entries(delivered, commit, strict=True).items()):
            _git(staging, "update-index", "--add", "--cacheinfo", "160000," + pinned + "," + path)
        _git(staging, "-c", "user.name=nanolize", "-c", "user.email=nanolize@localhost", "commit", "--quiet",
             "-m", "nanolize delivery of job " + config["job_id"] + " (" + status + ")")
        exported = _text_git(staging, "rev-parse", "HEAD")
        os.rename(staging, destination / name)
        record = {"schema_version": 1, "name": name, "path": str(destination / name), "commit": exported,
                  "created_at": _now(), "status": "saved", "url": None}
    except (OSError, RuntimeError, ValueError, IndexError, subprocess.SubprocessError) as error:
        if isinstance(error, WORKER_STOPS):
            raise  # the worker's own stop (its watchdog's, a hold) raised while the copy was built: no failure of it
        record = {"schema_version": 1, "status": "failed", "error": str(error)[:500], "created_at": _now()}
    finally:
        shutil.rmtree(staging, ignore_errors=True)  # gone once renamed into place
    _save(record_path, record)


def _holder_text(holder):
    if not (holder or {}).get("job_id"):
        return "another job on this repository"
    return "job " + holder["job_id"] + (" (its owner's call by hand)" if holder.get("by") == "owner" else "")


@contextlib.contextmanager
def _execution_slot(config):
    """Hold the repository's execution lock while the job runs: the jobs of one repository and
    their owners' calls by hand take turns. A job that finds it held says who holds it and waits,
    and the wait is no run time: its launch window moves on with it, in config.json too, which a
    status read takes the deadline from.

    The lock and the record that names its holder (_holding) do not change in one step: a holder
    takes the lock and then writes its name, and takes its name away before it lets the lock go. A
    look in between finds a held lock and no name, though no nameless job holds it. So a holder
    without a name is said only at the second look in a row that finds none: a whole wait for the
    lock lies between the two, in which the lock was not let go and nobody named itself."""
    job_dir, path = Path(config["job_dir"]), config["active_lock"]
    with contextlib.ExitStack() as stack:
        try:
            stack.enter_context(_lock(path, timeout=0))
        except TimeoutError:
            named, nameless = None, False  # the holder the last event named; whether the last look found no name
            while True:
                # The watchdog, which looks for a cancellation, starts with the run. On the worker's own
                # machine a cancel sends a signal; one from another machine leaves cancel.json alone, and
                # a worker that waited here took it only after the other job had ended, and ran.
                _guard(config)
                record = _lock_holder(config)
                holder, known = _holder_text(record), bool((record or {}).get("job_id"))
                if holder != named and (known or nameless):
                    _event(job_dir, "queued", "Waiting for " + holder + " to release this repository's execution "
                           "lock (one job runs on a repository at a time); the wait is not charged to the job's "
                           "time budget.", status="queued")
                    named = holder
                nameless = not known
                began = time.time()
                try:
                    stack.enter_context(_lock(path, timeout=BUDGET_HEARTBEAT_INTERVAL))
                    break
                except TimeoutError:
                    continue
                finally:
                    _postpone(config, time.time() - began)
                    try:
                        # The worker's heartbeat while it waits (the watchdog, which writes it, starts with
                        # the run): a reader on another machine tells a worker that waits from one that is
                        # gone by this file alone. The window just moved, so no run time is recorded for the wait.
                        _record_consumed(job_dir, config)
                    except (OSError, ValueError):
                        pass
        stack.enter_context(_holding(config, "worker"))
        yield


def _postpone(config, seconds):
    """Move the job's launch window by ``seconds`` that were no run time (see _execution_slot)."""
    if _finite(config.get("launch_epoch")) and _finite(config.get("deadline_epoch")):
        config.update(launch_epoch=config["launch_epoch"] + seconds, deadline_epoch=config["deadline_epoch"] + seconds)
        _save(Path(config["job_dir"]) / "config.json", config)


def _worker(path):
    config = _read(path)
    job_dir = Path(config["job_dir"])
    if config.get("execution_authorized") is not True:
        raise PermissionError("Execution worker has no owner authorization")
    try:
        status = _read(job_dir / "public.json").get("status")
    except (OSError, ValueError):
        status = None
    if status in TERMINAL:
        # A late worker (say, an uncertain scheduler submission that did start
        # after its launch was marked failed) changes nothing: no rewind, record or budget.
        print("nanolize worker: the job record is already terminal; nothing to do", file=sys.stderr)
        return 1
    own_process = process_identity(os.getpid())
    stopped = threading.Event()
    stop_reason, signalled = [], []
    _UNWINDING.clear()
    original_popen = subprocess.Popen
    tracked = {}
    tracking_lock = threading.Lock()
    children_path = job_dir / "launches" / config["launch_generation"] / "children.json"
    written = []

    def record_children(process=None):
        with tracking_lock:
            if process:
                identity = process_identity(process.pid)
                if identity:
                    tracked[identity["pid"]] = identity
            if own_process:
                for identity in descendant_identities(own_process):
                    tracked[identity["pid"]] = identity
            alive = sorted((value for value in tracked.values() if process_matches(value)),
                           key=lambda value: value["pid"])
            record = {"owner": config["launch_owner"], "processes": alive}
            if written and written[0] == record:
                return  # Unchanged: no rewrite or fsync.
            _save(children_path, record)
            written[:] = [record]

    class TrackedPopen(original_popen):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            if kwargs.get("start_new_session"):
                try:
                    record_children(self)
                except (OSError, ValueError):
                    pass  # Tracked in memory; the watchdog retries the write and fails only if it persists.

    subprocess.Popen = TrackedPopen

    def on_signal(signum, frame):
        # Once: a stop (the owner's SIGTERM, the watchdog's, or one the pipeline found itself, see
        # _stopping) unwinds through cleanup that saves receipts and records, which a second
        # exception would cut short.
        if signalled or _UNWINDING.is_set():
            return
        signalled.append(signum)
        if stop_reason:
            raise stop_reason[0]
        raise JobCancelled("Worker interrupted; candidate and evidence retained")

    previous_handler = signal.signal(signal.SIGTERM, on_signal)

    def stop(error):
        stop_reason.append(error)
        os.kill(os.getpid(), signal.SIGTERM)

    def watchdog():
        # Cancellation and the deadline are checked every tick (a stat and a clock
        # read). The /proc scan runs about once a second and children.json is
        # rewritten only when owned processes change. A transient scan or write
        # error is retried; only WATCHDOG_FAILURE_LIMIT consecutive failures stop the job.
        next_scan = next_heartbeat = 0.0
        failures = 0
        while not stopped.wait(WATCHDOG_TICK):
            now = time.monotonic()
            scan = now >= next_scan
            try:
                _guard(config)
                if scan:
                    next_scan = now + WATCHDOG_SCAN_INTERVAL
                    record_children()
                    if now >= next_heartbeat:
                        _record_consumed(job_dir, config)
                        next_heartbeat = now + BUDGET_HEARTBEAT_INTERVAL
            except JobStopped as error:
                stop(error)
                return
            except (OSError, ValueError) as error:
                failures += 1
                if failures >= WATCHDOG_FAILURE_LIMIT:
                    stop(ResourceTrackingFailed("Owned resource tracking failed: " + str(error)))
                    return
                continue
            if scan:
                failures = 0

    try:
        with _execution_slot(config):
            # The run starts once the job holds the lock: from here on its time is charged and bounded.
            threading.Thread(target=watchdog, name="nanolize-budget-watchdog", daemon=True).start()
            _pipeline(config)
            stopped.set()
        try:
            _record_consumed(job_dir, config)
        except (OSError, ValueError):
            pass
    except BaseException as error:
        stopped.set()
        late = isinstance(error, JobAlreadyTerminal)
        if not late:
            try:
                # First, while the controller's shutdown grace period lasts.
                _record_consumed(job_dir, config)
            except (OSError, ValueError):
                pass
        releases = []
        if own_process:
            releases.append(terminate_owned_processes(own_process, include_root=False))
        else:
            releases.append({"stopped": False, "reason": "worker_identity_unavailable"})
        with tracking_lock:
            children = list(tracked.values())
        for child in children:
            if process_matches(child):
                releases.append(terminate_owned_processes(child))
        cleanup_pending = any(not item.get("stopped", False) for item in releases)
        if late:
            # The record turned terminal while this worker ran (see _event). Its
            # status, failure reason and cleanup state stay exactly as recorded.
            return 1
        _save(job_dir / "cleanup.json", {"owner_profile": config["owner_profile"], "time": _now(),
            "state": "cleanup_pending" if cleanup_pending else "released", "resources": releases,
            "retained_artifacts": ["worktree", "branch", "baseline", "private_logs", "authoring"]})
        _save(job_dir / "failure.json", {"type": type(error).__name__, "message": str(error)})
        cancellation = _read(job_dir / "cancel.json") if (job_dir / "cancel.json").exists() else None
        # The recorded reason decides: an interrupt or a refused event can surface before the
        # worker's own deadline check, and it raises a cancellation whatever the reason was.
        budget = isinstance(error, JobBudgetExceeded) or (
            isinstance(error, JobCancelled) and (cancellation or {}).get("reason") == "budget_exhausted")
        cancelled = not budget and (isinstance(error, JobCancelled) or cancellation is not None)
        # A signal that neither the owner's cancellation nor this worker's own watchdog explains (the
        # machine restarts, the session or the allocation ends, a kill, nanolize stop) before the job's
        # first checkpoint: the freeze was interrupted, and the record says that no resume continues it
        # (FREEZE_INTERRUPTED). With a checkpoint such a job is cancelled and offers its resume, as before.
        # Only of a job that began its freeze, which starts with its worktree: a signal during the trial of
        # the runners, the job's first step, or during the wait for its repository leaves the record it left
        # before (cancelled), and is not told that a freeze it never began cannot be resumed.
        interrupted = (isinstance(error, JobCancelled) and cancellation is None and not stop_reason
                       and not _has_checkpoint(job_dir) and (job_dir / "worktree").exists())
        # Resume needs a checkpoint, unchanged sealed evidence and unused budget.
        from . import pair
        # A draft job that cannot finish its first implementation is not continued (pair.DraftIncomplete):
        # its main job writes the first implementation itself.
        incomplete = isinstance(error, pair.DraftIncomplete)
        resumable = (not budget and not incomplete
                     and (isinstance(error, ProgressChanged) or not isinstance(error, CheckpointInvalid))
                     and _has_checkpoint(job_dir) and _budget_remaining(job_dir, config) > 0)
        reason = getattr(error, "reason", None)
        reason = reason if isinstance(reason, str) and _REJECTION_CODE.fullmatch(reason) else "rejected_output"
        # A hold or an owner wait is no failure of a controller job: it is paused. An unavailable
        # runner is an error, so that job stays failed with its resume offer, as fixed jobs do.
        from . import check_executor
        from .job_tools import ledger
        # So is one that ran out of time or of its owner's tokens (not of attempts), and one whose
        # compute node cannot be used: each waits for its owner with everything kept.
        # So is one whose runner failed the trial call of its first step: nothing was done before it.
        # A job that created nothing yet (no worktree) continues from the start; one with a checkpoint
        # from there. In between (its freeze ran, no checkpoint) only two stops are continued, and a
        # controller job's hold (``held`` below). That is why a
        # job under auto whose node cannot be used there does not get here: it moves its checks to
        # this machine and goes on (check_executor.in_freeze); what does get here says why it did not.
        fresh = not _has_checkpoint(job_dir) and not (job_dir / "worktree").exists()
        # One: the original changed under the job's first baseline
        # capture (baseline_guard.OriginalChanged). That capture kept nothing, the freeze steps
        # before it are complete and nothing rolls them back, so a resumed job goes on at the
        # capture (job_tools.freeze takes the steps of earlier launches as done). In the job's own
        # worktree layout only: the shared one's baseline is plugin's, captured without that guard.
        # And only where that launch can go on (_recapturable). A capture dropped for nothing but the
        # kind of compute node its checks ended on (PlaceChanged) reaches this stop only after the
        # job made it again by itself (job_tools.freeze._first_capture: ``captures`` times in all).
        from .baseline_guard import OriginalChanged, PlaceChanged
        from .job_tools import layout
        recapture = (isinstance(error, OriginalChanged) and not fresh and not _has_checkpoint(job_dir)
                     and layout(config) != "shared" and _budget_remaining(job_dir, config) > 0
                     and _recapturable(config))
        waits = (None if cancelled
                 else "runner_trial_failed" if isinstance(error, RunnerTrialFailed)  # the job's first step
                 else "checks_unrunnable" if isinstance(error, ChecksUnrunnable)  # before anything was created
                 # The main job of a pair waits for its node in its freeze too (its checks run on a node and
                 # nowhere else, pair.executor): the freeze steps that ended stand (freeze._in_order), and the
                 # step that met the node kept nothing and is made again.
                 else "check_executor_unavailable" if isinstance(error, CheckExecutorUnavailable) and (
                     fresh or _has_checkpoint(job_dir) or (pair.role(config) == "main" and not isinstance(
                         error, check_executor.NoGpuHere) and _budget_remaining(job_dir, config) > 0))
                 else "original_changed" if recapture
                 # The other: a stop the controller's agent did not answer at (strategies.controller._unanswered),
                 # which waits wherever it comes: a resumed freeze goes on after the steps it ran
                 # (freeze._in_order), and the agent is asked again.
                 else "controller_unavailable" if isinstance(error, ControllerUnanswered)
                 # And a scope baseline with more findings than a job goes on with by itself (ScopeFailures): raised
                 # in the freeze of a controller job, whose resumed freeze goes on after the capture that found them.
                 else "scope_failures" if isinstance(error, ScopeFailures) and _budget_remaining(job_dir, config) > 0
                 else None if not _has_checkpoint(job_dir)
                 else None if not budget or isinstance(error, RejectedOutputLimit)
                 else "token_budget_exhausted" if isinstance(error, TokenBudgetExceeded) else "budget_exhausted")
        # The owner's hold pauses a controller job where it has a checkpoint to go on from, and in its freeze
        # too, where it has none: the worker takes a hold there for a controller job only (job_runner._held),
        # and a resumed freeze goes on after the steps that ran.
        held = isinstance(error, JobHeld) and not cancelled and ledger.enabled(config) and (
            resumable or not budget and not _has_checkpoint(job_dir) and _budget_remaining(job_dir, config) > 0)
        paused = bool(waits) or held
        # Public text only: built here, so the record update holds no exception reference.
        stop_phase = "cancelled" if cancelled else "budget_exhausted" if budget else "failed"
        stop_status = "cancelled" if cancelled else "failed"
        stop_error = (FREEZE_INTERRUPTED if interrupted
                      else "Job cancelled." if cancelled
                      else "The rewrite runner output was rejected (" + reason + ") and the configured attempt "
                           "limit was reached." if isinstance(error, RejectedOutputLimit)
                      else _budget_pause(waits, config, job_dir) if waits in ("budget_exhausted", "token_budget_exhausted")
                      else "Job time or attempt budget exhausted." if budget
                      else _trial_pause(error) if isinstance(error, RunnerTrialFailed)
                      # What the runner said is the provider's text: it stays in the private record.
                      else "The rewrite runner could not run: its account is at a usage or rate limit, or the model "
                           "service refused or failed the session. What it said is in the job's private failure.json. "
                           "Resume the job once the runner can run again." if reason == "runner_unavailable"
                      else "The rewrite runner output was rejected repeatedly (last: " + reason
                           + "); fix the runner, then resume." if isinstance(error, RunnerOutputRejected)
                      else str(error) + ". Nothing was run or spent. Exclude them (nanolize job-resume "
                           "--exclude-unrunnable): the job then runs without them, and none of them is a failure "
                           "or repaired: " + "; ".join(EXCLUDED_REPORTED[kind] for kind in getattr(
                               error, "kinds", None) or EXCLUDED_REPORTED) + ". Or run the job where a GPU can be "
                           "used: resume it once this machine or a compute node has one, or cancel it. The checks "
                           "are named in the job's " + UNRUNNABLE + "."
                           if isinstance(error, ChecksUnrunnable)
                      else "This job asks for GPUs for every batch of its checks (check_executor gpus). It settled "
                           "when it started that its checks run on this machine, which has no GPU now. No check was "
                           "run. Resume the job on a machine that has one."
                           if isinstance(error, check_executor.NoGpuHere) and waits and getattr(error, "settled", None) == "local"
                      else "This job asks for GPUs for every batch of its checks (check_executor gpus). Its checks run "
                           "on a compute node, and this process keeps every check on this machine ("
                           + check_executor.ENVIRONMENT + "=local), which has no GPU. No check was run. Resume the job "
                           "without that variable."
                           if isinstance(error, check_executor.NoGpuHere) and waits and getattr(error, "settled", None) == "slurm"
                      else "This job asks for GPUs for every batch of its checks (check_executor gpus), and its "
                           "checks would run on this machine (" + public_reason(getattr(error, "why", None))
                           + "), which has no GPU. No check was run. Resume the job where a compute node with GPUs "
                           "can be used (a resume looks again), or cancel it and start one without check_executor "
                           "gpus, whose checks declare the GPUs they need: that job asks its owner which of them to "
                           "leave out."
                           if isinstance(error, check_executor.NoGpuHere) and waits
                      else "This job asks for GPUs for every batch of its checks (check_executor gpus), and its "
                           "checks would run on this machine, which has no GPU. No check was run, and nothing "
                           "continues a job from where this one stopped. Start it again where a compute node with "
                           "GPUs can be used, or without check_executor gpus and with checks that declare the GPUs "
                           "they need."
                           if isinstance(error, check_executor.NoGpuHere)
                      # A batch that the scheduler ended for its memory, also where the request that was sent
                      # once more ended another way (check_executor.for_memory): the cause's words alone. The move
                      # to this machine that the branches below offer would run as many checks at once here. Said
                      # before the job that created nothing, which was told to start one with check_executor
                      # local; a job that does not wait, and the main job of a pair whose freeze has steps to
                      # keep, are told below, in the words of those stops (which say the cause's too).
                      else _node_unusable(error) + "; " + _node_cause(error)[2] + ". " + _node_cause(error)[1]
                           if isinstance(error, CheckExecutorUnavailable) and check_executor.for_memory(error)
                           and waits and (fresh or pair.role(config) != "main")
                      # What happened is said for each cause in words of its own (_node_unusable, _node_cause),
                      # then what stays true and what the owner does.
                      else _node_unusable(error, "The compute node this job's checks were to run on could not be used")
                           + "; nothing was created or run. "
                           + (_node_cause(error)[1] + " Or cancel" if _node_cause(error)[1]
                              else "Resume the job once the scheduler can run a batch (a resume asks again), or cancel")
                           + " it and start one with "
                           "check_executor local." if isinstance(error, CheckExecutorUnavailable) and fresh
                      else _node_lost_in_freeze(error, config)
                           if isinstance(error, CheckExecutorUnavailable) and not waits
                      else _node_unusable(error) + "; " + _node_cause(error)[2] + ", and the freeze steps that ended "
                           "are kept. " + (_node_cause(error)[1] or "Resume the job once the scheduler runs batches "
                           "again.") + " This is the main job of "
                           "a pair: its checks stay on a compute node, and its draft job goes on writing meanwhile."
                           if isinstance(error, CheckExecutorUnavailable) and pair.role(config) == "main"
                      # A job with a checkpoint: what to do is the cause's where the error names one, then what
                      # the kind of job allows. An error that names none is told with what the executor said and
                      # the advice such a job always got.
                      else _node_unusable(error) + "; " + _node_cause(error)[2] + ". "
                           + (_node_cause(error)[1] + " Or move" if _node_cause(error)[1]
                              else "Resume the job once the scheduler can run it again, or move")
                           + " its checks to this machine (nanolize "
                           "job-resume --checks-local), where its baseline is captured again."
                           if isinstance(error, CheckExecutorUnavailable) and ledger.enabled(config)
                           and not check_executor.gpu_bound(config)
                      else _node_unusable(error) + "; " + _node_cause(error)[2] + ". "
                           + (_node_cause(error)[1] or "Resume the job once the scheduler can run it again.")
                           + " Its checks need a GPU, which this machine has "
                           "not, so they cannot be moved here."
                           if isinstance(error, CheckExecutorUnavailable) and ledger.enabled(config)
                      else _node_unusable(error) + "; " + _node_cause(error)[2] + ". "
                           + (_node_cause(error)[1] or "Resume the job once the scheduler can run it again.")
                           + " A fixed job's baseline is sealed with its "
                           "contract, so its checks cannot be moved to this machine: the other way is a new run "
                           "with check_executor local." if isinstance(error, CheckExecutorUnavailable)
                      # A scope baseline that stops a job whose run time is used up is no wait: nothing continues a
                      # job from its freeze without time, so its text offers no resume (public_text does).
                      else "The scope baseline found more scope failures in one run than a job goes on with by "
                           "itself, and this job has no run time left, so nothing continues it. The job's "
                           "scope-baseline.json names what was found. "
                           + ("This is the draft job of a pair: its main job goes on and writes the first "
                              "implementation itself." if pair.role(config) == "draft"
                              else "Start a new run: with a corrected selection (keep the capability, declare the "
                                   "dependency, move the file to a kept capability or carry it), or with the same "
                                   "selection and more run time.")
                           if isinstance(error, ScopeFailures) and not waits
                      else error.public_text if isinstance(error, (ControllerUnanswered, ScopeFailures))
                      else "Waiting for the owner to authorize the controller's revision request (nanolize "
                           "job-authorize); then resume the job." if isinstance(error, AwaitingAuthorization)
                      else "Waiting for the owner to answer the controller's question (nanolize job-answer); "
                           "then resume the job." + UNATTENDED_HINT if isinstance(error, AwaitingOwner)
                      else HELD_SAID if isinstance(error, JobHeld)
                      else "The draft job could not finish the first implementation (" + public_reason(str(error))
                           + "). Its main job writes the first implementation itself; nothing continues this job."
                      if incomplete
                      else public_reason(str(error)) + (
                               ", in each of the " + str(error.captures) + " captures the job made (it captured "
                               "again by itself after the first). Nothing of those captures was kept"
                               if getattr(error, "captures", 1) > 1 else ". Nothing of that capture was kept")
                           + ", and what the job froze before stands. Nothing has to be repaired: resume the job "
                           "and its baseline is captured again, on the kind of node the job is on now. Where the "
                           "scheduler keeps giving the batches of one capture nodes of more than one kind, a new "
                           "job whose check_executor names the nodes to use or to leave out (nodelist, exclude, "
                           "constraint) keeps its batches on one kind."
                           if waits == "original_changed" and isinstance(error, PlaceChanged)
                      else public_reason(str(error)) + ". Nothing of that capture was kept, and what the job "
                           "froze before it stands. Resume the job once the cause is gone: its baseline is captured "
                           "again." if waits == "original_changed"
                      else "What the original's checks read changed while this job observed it ("
                           + public_reason(str(error)) + "); that observation was not kept. Resume the job once the "
                           "cause is gone." if isinstance(error, OriginalChanged) and resumable
                      else "What the original's checks read changed while this job was being frozen ("
                           + public_reason(str(error)) + "); that observation was not kept, and nothing continues a "
                           "job from there. Start a new run once the cause is gone." if isinstance(error, OriginalChanged)
                      else "The job's progress changed outside its steps; resume it to return to its last "
                           "checkpoint." if isinstance(error, ProgressChanged)
                      else "Not resumable: " + error.public_reason if isinstance(error, CheckpointInvalid)
                      # The loader's message names the file and the place of the fault and nothing of the job.
                      else "The texts this job's agents are told could not be read: " + str(error)[:300] + ". That "
                           "is a fault of this nanolize installation, not of the job's work, and what the job "
                           "froze or wrote stands. Repair the installation (install nanolize again) before a job "
                           "is started or resumed." if isinstance(error, prompts.PromptCatalogError)
                      else "The execution pipeline could not complete.")
        if (isinstance(error, CheckExecutorUnavailable) and not isinstance(error, check_executor.NoGpuHere)
                and not cancelled and not interrupted and not budget):
            # Which check made the batch ask for its GPUs, and how many: said behind whatever the stop says.
            stop_error += _gpus_asked(error, config)

        def settle(current):
            if current.get("status") in TERMINAL and current.get("result"):
                # The saved result wins, even over a cancellation that raced with it.
                return _with_event(current, current["phase"],
                                   "Owned computation stopped after a terminal result; verification evidence is retained.",
                                   current["status"], cleanup_pending=cleanup_pending)
            # The owner's hold takes effect with this event, paused or (a fixed job) failed: it says whose it is.
            hold = {"event_codes": [OWNER_HOLD_REQUESTED]} if stop_error == HELD_SAID else {}
            if paused:  # what it waits for is the event's message, not an error
                return _paused(current, stop_error, cleanup_pending=cleanup_pending,
                               **({"waits_for": waits} if waits else {}), **hold)
            return _with_event(current, stop_phase,
                               "The execution worker was stopped during the freeze, before the contract was sealed."
                               if interrupted else
                               "Execution stopped; private candidate and evidence are retained for owner review.",
                               stop_status, error=stop_error, resume_available=resumable,
                               cleanup_pending=cleanup_pending, **({"interrupted": "freeze"} if interrupted else {}),
                               **hold)

        settled = _update_public(job_dir, settle)
        if pair.role(config) == "main" and settled.get("status") in ENDED and not settled.get("result"):
            # A main job that ended without a delivery leaves nobody to import the draft: its draft job
            # stops too, and what it wrote stays. A main job that only waits (paused) lets it write on.
            partner = pair.partner(config)["job_id"]
            try:
                pair.controller(config).cancel(partner, with_main=True)
            except (OSError, ValueError, KeyError, RuntimeError, JobStopped) as error:
                # A draft job that was not reached writes on for nobody: the main job's record names it.
                try:
                    ExecutionController._note(job_dir, "The draft job of this pair (" + partner + ") did not take "
                                              "the cancel (" + type(error).__name__ + "); cancel it by its id.",
                                              "draft_not_reached")
                except (OSError, ValueError, KeyError, RuntimeError):
                    pass
        elif pair.role(config) == "main" and waits == "scope_failures":
            # A main job that waits for its owner's word on the selection: its draft job writes for a
            # selection that may be given up, so it holds after the step it is in (an author call that
            # runs ends first). A resume of the main job resumes a draft job that this hold stopped; one that
            # paused for its own scope baseline, as a rule before this job did, stays paused (_resume_draft).
            partner = pair.partner(config)["job_id"]
            try:
                pair.controller(config).hold(partner, with_main=True)
                note = ("The draft job of this pair (" + partner + ") was asked to hold after its current step: "
                        "it starts no further author call while this job waits.", "draft_held")
            except (OSError, ValueError, KeyError, RuntimeError, JobStopped) as error:
                note = ("The draft job of this pair (" + partner + ") did not take the hold ("
                        + type(error).__name__ + "); hold or cancel it by its id.", "draft_not_reached")
            try:
                ExecutionController._note(job_dir, *note)
            except (OSError, ValueError, KeyError, RuntimeError):
                pass
        elif pair.role(config) == "draft" and waits == "scope_failures":
            # A draft job that waits for its owner's word by itself. It makes its scope baseline on this machine
            # before its main job has finished its first capture on a node, so it stops first and alone, and the
            # main job's own run may not stop it at all. Without a word on the main job's record, whoever follows
            # the main job learns of it at the import, from the event that the draft was given up.
            try:
                ExecutionController._note(
                    pair.partner(config)["job_dir"],
                    "The draft job of this pair (" + str(settled.get("job_id") or config.get("job_id")) + ") paused by "
                    "itself: its scope baseline found more scope failures in one run than a job goes on with (its own "
                    "record says how many, and for which capabilities). It calls no author while it waits. A resume "
                    "of this job does not resume it: it goes on with what it found when it is resumed by its own id "
                    "(nanolize job-resume), which is its owner's word on that job; left paused, this job's import "
                    "finds it so and this job writes the first implementation itself.", "draft_paused")
            except (OSError, ValueError, KeyError, RuntimeError):
                pass
        return 1
    finally:
        stopped.set()
        subprocess.Popen = original_popen
        signal.signal(signal.SIGTERM, previous_handler)
        try:
            # The worker's last write. A reader that cannot see this process knows by it at once that the
            # worker ended (execution_backends.exited); by the heartbeat alone it knew after 50 s, and a
            # cleanup made meanwhile wrote the record this worker had settled back to "cancelling".
            _save(children_path.with_name(EXITED), {"owner": config["launch_owner"]})
        except (OSError, ValueError):
            pass
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", required=True)
    args = parser.parse_args(argv)
    try:
        # The draft job of a local pair yields the processor to its main job: this process, and with it
        # every session, check and build it starts. Here and not in _worker, which a test runs in its own process.
        from . import pair
        pair.lower_priority(_read(args.worker))
    except (OSError, ValueError):
        pass  # a configuration that cannot be read is _worker's to say
    return _worker(args.worker)


if __name__ == "__main__":
    # Run the importable module, not this __main__ copy: job tools raise its exception
    # classes, which _worker must recognize (a stop, a hold, invalid evidence).
    from nanolize import execution as _canonical
    raise SystemExit(_canonical.main())
