# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""What nanolize keeps from the processes it confines, and what bubblewrap can do for them here.

Two kinds of process run inside bubblewrap: a session of the Claude Code adapters
(runners._claude_session.sandbox) and a check (check_sandbox). Both see the machine read-only,
and both are kept from the same places of the account that runs them (kept_back) and from what
the job names as private (private): they run code that is not the owner's, and what such code can
read it can use and, with a network, send.

Nothing here is of one host or one run.
"""
from __future__ import annotations

import contextlib
import functools
import json
import os
from pathlib import Path
import stat
import subprocess
import tempfile

# What a job names as private to it (its state, the original checkout), in the environment of the
# processes it starts. The job knows these paths whatever a settings file, which an agent often
# writes, lists. Two variables, written together (told): PRIVATE_JSON, one JSON array that holds
# every path whole, which a reader takes when it is set; and PRIVATE, the paths separated like
# PATH, the one variable every nanolize before knew, for a reader of another installation.
PRIVATE = "NANOLIZE_PRIVATE_PATHS"
PRIVATE_JSON = "NANOLIZE_PRIVATE_PATHS_JSON"
SOCKETS = "/run/user/%d"  # where an account's bus and service manager listen, by the account's number
# Below /run and /var/run: where services of the machine listen that start a program, or vouch for
# the account, for whoever reaches them: the scheduler and the key service it trusts (a job
# submitted through them runs on a node, as the account, outside every sandbox), terminal
# multiplexers (a command typed into the account's open shell), container engines, the message bus.
SERVICES = ("munge", "slurm", "screen", "tmux", "dbus", "docker.sock", "docker", "podman", "containerd", "crio")
ADAPTERS = "nanolize-claude-%d"  # in the temporary directory, by the account's number: see adapters
AGY_ADAPTERS = "nanolize-agy-%d"  # in the temporary directory, by the account's number: see agy_adapters
VERIFIER = "nanolize-verifier-%d"  # in the temporary directory, by the account's number: see scratch_of
INDEX_BUILDS = "nanolize-code-index-%d"  # in a temporary directory, by the account's number: see index_builds
# Below the home directory: where an account keeps its logins and keys, what its shells and
# programs remember, where its browsers keep their profiles and where agents keep their sessions
# and their settings (Claude Code's own directory where the account names another is added by
# claude_config: the one in the home directory is kept back as well, an account may have both).
# The list names what is common; what an account keeps elsewhere, its owner hides (the adapters'
# ``hide``).
OWNERS = (".ssh", ".gnupg", ".pki", ".aws", ".azure", ".oci", ".kube", ".docker", ".netrc", ".git-credentials", ".npmrc",
          ".pypirc", ".config/gh", ".config/gcloud", ".config/git/credentials", ".config/glab-cli", ".config/hub",
          ".config/rclone", ".config/op", ".config/1Password", ".config/Bitwarden", ".config/sops", ".password-store",
          ".local/share/keyrings", ".vault-token", ".terraform.d", ".terraformrc", ".cargo/credentials",
          ".cargo/credentials.toml", ".gem/credentials", ".m2/settings.xml", ".gradle/gradle.properties",
          ".config/pip", ".pip", ".huggingface", ".cache/huggingface/token", ".cache/huggingface/stored_tokens",
          ".kaggle", ".boto", ".s3cfg", ".databrickscfg", ".dbt", ".snowsql", ".pgpass", ".my.cnf", ".ngc",
          ".cloudflared", ".config/containers/auth.json", ".config/anthropic", ".config/openai", ".env",
          ".jupyter", ".local/share/jupyter/runtime", ".screen",
          ".mozilla", ".config/google-chrome", ".config/chromium", ".config/BraveSoftware", ".config/microsoft-edge",
          ".config/Code", ".config/Slack",
          ".bash_history", ".zsh_history", ".zhistory", ".histfile", ".python_history", ".local/share/fish/fish_history",
          ".psql_history", ".mysql_history", ".sqlite_history", ".node_repl_history", ".lesshst", ".viminfo",
          ".ipython",
          ".codex", ".gemini", ".claude", ".claude.json", ".claude.json.backup", ".pi", ".omp", ".cursor", ".config/Cursor", ".copilot",
          ".config/github-copilot", ".config/opencode", ".local/share/opencode", ".aider.conf.yml",
          ".aider.chat.history.md", ".aider.input.history", ".continue", ".codeium", ".windsurf", ".qwen", ".kiro",
          ".cline", ".openhands", ".config/goose", ".local/share/goose", ".config/amp", ".amp")
# Not passed on into a sandbox: they name places of the account that the sandbox does not hold (its
# sockets and agents, its temporary directory, where it keeps its settings and caches), and what
# the job told its own processes alone.
OUTSIDE = ("XDG_CONFIG_HOME", "XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME", "XDG_RUNTIME_DIR",
           "DBUS_SESSION_BUS_ADDRESS", "DBUS_SYSTEM_BUS_ADDRESS", "SSH_AUTH_SOCK", "SSH_AGENT_PID", "GPG_AGENT_INFO",
           "TMPDIR", "TEMP", "TMP", "CODEX_HOME", "PI_CODING_AGENT_DIR", "PI_CODING_AGENT_SESSION_DIR",
           "TMUX", "TMUX_PANE", "TMUX_TMPDIR", "STY", "SCREENDIR",
           "DOCKER_HOST", "CONTAINER_HOST")
PROBE = 30  # seconds the sandbox program gets to show what it can do (processes, usable)
TRIES = 3   # times it is asked before "it cannot" is believed: a machine that is busy for a moment can
TEMPORARY = ("/tmp", "/var/tmp")  # the machine's temporary directories, beside the one the environment names
# The sandbox program's options for the processes inside, by what the machine lets it do (processes).
PROCESSES = {"own": ["--unshare-pid", "--proc", "/proc"], "shared": ["--proc", "/proc"]}

def real(path):
    return Path(os.path.realpath(path))


def under(path, others):
    """The first of ``others`` that is ``path`` or holds it, else None."""
    return next((other for other in others if path == other or path.is_relative_to(other)), None)


def outermost(paths):
    """``paths`` without duplicates and without those inside another of them, parents first."""
    kept = []
    for path in sorted(set(paths), key=lambda item: (len(item.parts), str(item))):
        if under(path, kept) is None:
            kept.append(path)
    return kept


def temporary():
    """The temporary directories of the machine and of this account, each at its real place, without
    those inside another: TEMPORARY and the one this process's environment names. Programs keep
    sockets there (an SSH agent's, an editor's, a terminal multiplexer's), which a mount for reading
    only does not close, so a sandbox gives its process empty ones instead."""
    return outermost([real(path) for path in (*TEMPORARY, tempfile.gettempdir())])


def tried(command):
    """Whether the sandbox program does what ``command`` asks of it on this machine, found by
    asking, up to TRIES times: a first "no" may be the machine's (too busy to answer in time, out
    of namespaces for a moment), and it would stand for the whole process."""
    for _ in range(TRIES):
        try:
            if subprocess.run(command, cwd="/", stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                              stderr=subprocess.DEVNULL, timeout=PROBE).returncode == 0:
                return True
        except (OSError, subprocess.TimeoutExpired):
            pass
    return False


def claude_config():
    """Claude Code's own directory of the account, where it keeps the login, the settings and the
    instructions of the account and every session it saved: CLAUDE_CONFIG_DIR as this process has
    it, else ``.claude`` in the home directory."""
    named = os.environ.get("CLAUDE_CONFIG_DIR")
    return Path(os.path.abspath(named)) if named else Path.home() / ".claude"


def gemini_config():
    """Antigravity / Gemini CLI's own directory of the account (``~/.gemini``)."""
    return Path.home() / ".gemini"


def pi_config():
    """Pi's own agent directory of the account, where it keeps auth.json, models.json, settings and
    saved sessions: PI_CODING_AGENT_DIR as this process has it, else ``.pi/agent`` in the home
    directory."""
    named = os.environ.get("PI_CODING_AGENT_DIR")
    return Path(os.path.abspath(named)) if named else Path.home() / ".pi" / "agent"


def omp_config():
    """OMP's own agent directory of the account, where it keeps config.yml, models.yml, agent.db and
    saved sessions: PI_CODING_AGENT_DIR (honored by OMP) as this process has it, else ``.omp/agent``
    in the home directory."""
    named = os.environ.get("PI_CODING_AGENT_DIR")
    return Path(os.path.abspath(named)) if named else Path.home() / ".omp" / "agent"


def adapters():
    """Where the Claude Code adapters keep what is theirs alone during a call (the directory behind a
    session's home, with the session's copy of the login in it; a role's handoff; the record of a
    call that is not kept): one directory for the account in the temporary directory, or None
    where an account has no number (Windows, where no adapter confines anything). The adapters
    make it (runners._claude_session.private); it is named here because no other sandbox, and no
    Codex session, is to read it either."""
    return Path(tempfile.gettempdir()) / (ADAPTERS % os.getuid()) if hasattr(os, "getuid") else None


def agy_adapters():
    """Where the Antigravity CLI adapters keep what is theirs alone during a call."""
    return Path(tempfile.gettempdir()) / (AGY_ADAPTERS % os.getuid()) if hasattr(os, "getuid") else None


# Per-turn agent-harness markers (omp's leftover-process scanner keys on OMP_BASH_SESSION and reads
# matching processes with process_vm_readv; Claude Code exports its own session markers). A detached
# nanolize daemon outlives the CLI call that spawned it: keeping these markers makes the harness
# probe the daemon on every turn (Yama `ptrace attach` audit spam) and reap it as a leftover bash
# process when the interactive session exits.
HARNESS_SESSION_VARS = frozenset({
    "OMP_BASH_SESSION",
    "PI_SESSION_FILE",
    "PI_SESSION_ID",
    "PI_TOOL_CALL_ID",
    "PI_TERMINAL_OWNER_PID",
    "PI_TOUCH_ID",
    "PI_TOUCH_SOCK",
    "PI_TOUCH_SYNC",
    "CLAUDECODE",
    "CLAUDE_CODE_ENTRYPOINT",
    "CLAUDE_CODE_SESSION_ID",
})


def detached_environment(env=None):
    """A copy of ``env`` (default ``os.environ``) without per-turn agent-harness session markers."""
    source = os.environ if env is None else env
    return {key: value for key, value in source.items() if key not in HARNESS_SESSION_VARS}


def index_builds():
    """Where the builds of a structure index make their scratch directories (codegraph_tool.
    _scratch_home): one directory of the account in each temporary directory a build may choose,
    the one this process's environment names and the machine's (TEMPORARY); nothing where an
    account has no number (Windows, where nothing is confined). For the time of a build a
    scratch directory holds a copy of the whole original commit, its tests included, and a build
    that was killed leaves its copy until a later build finds it a day old. The directories are
    made for the account alone, which keeps other accounts out and not a session of the same
    account. Every sandbox of nanolize's own gives its process empty temporary directories
    (temporary), so these are closed to a check and to a Claude Code session with the directory
    they lie in, and are not among what kept_back names: a mount for one would be a second
    cover. A Codex session is denied the temporary directories by rules, and not all of them in
    every case, so these are named for it (codex_boundary.withheld). A build inside a job makes
    its scratch directory in the job's own directory for temporary trees (scratch), which the
    job names itself.

    What this does not hold: the directory of a build whose process had another temporary
    directory than this one and than the machine's; and, for a Codex session whose temporary
    directory is not closed whole (it holds the account's home directory, or something stays
    readable in it for that session: codex_boundary.rules), a directory that the account's first
    build there makes after the session has started (a Codex rule closes what is there when the
    session starts)."""
    if not hasattr(os, "getuid"):
        return []
    return list(dict.fromkeys(Path(base) / (INDEX_BUILDS % os.getuid()) for base in (tempfile.gettempdir(), *TEMPORARY)))


def scratch_of(job_id):
    """Where the job ``job_id`` makes the temporary trees of its checks (see scratch): a directory
    of its own in one directory of the account in the temporary directory; None where an account
    has no number (Windows, where nothing is confined). A job names it among its private paths
    (codex_boundary.private_paths), and the directory of its partner in a pair too."""
    return Path(tempfile.gettempdir()) / (VERIFIER % os.getuid()) / str(job_id) if hasattr(os, "getuid") else None


def scratch(environment=None):
    """The directory in which the process that runs a job's checks makes what it needs for a while:
    the copies of a tree that checks run in at once, the exports of the original with a leaf
    knocked out, a check's own temporary directory, the reports of its cases. None outside a job:
    the system's temporary directory then, as it always was.

    These hold the original's source and tests, and a session that may read the temporary
    directory (a Codex session's sandbox leaves it readable) would read them there. So a job keeps
    them in a directory it names as private (scratch_of, among what ``environment`` names: the one
    this context's children inherit unless given), which every sandbox hides. The job's own (the
    first of them named) is made here when it is not there, for the account alone; its partner's
    in a pair is the partner's to make, and stays closed to this job's sessions whether it is
    there yet or not. On a compute node, which takes the worker's environment, it is made on the
    node's own disk; where it cannot be made there,
    the system's temporary directory serves (no session runs on a node). So it does where a
    directory of that name is not the account's own, or others can enter it: nothing is made in
    such a directory, and no job stops because another account put one there. The trees are then
    as private as they were before (each is made for the account alone; a Codex session is denied
    the temporary directory whole, codex_boundary.shared_temporary)."""
    if not hasattr(os, "getuid"):
        return None
    if environment is None:
        from . import runtime_guard
        environment = runtime_guard.inherited()
    own = next((item for item in map(Path, private(environment))
                if item.parent.name.startswith(VERIFIER.partition("%")[0])), None)
    if own is None:
        return None
    for path in (own.parent, own):
        try:
            try:
                os.mkdir(path, 0o700)
            except FileExistsError:
                pass
            status = os.lstat(path)
        except OSError:
            return None  # it cannot be made here (a node whose temporary directory is elsewhere)
        if not stat.S_ISDIR(status.st_mode) or status.st_uid != os.getuid() or status.st_mode & 0o077:
            return None  # not this account's own private directory: never used
    return str(own)


def release_scratch(path):
    """Remove a job's directory for temporary trees (``path``, as scratch returned it) once it is
    empty (each tree went with the check it was made for); one that still holds something, or is
    not there, stays as it is. When a launch of the job ends: the next one makes it again, and a
    session that names it as denied finds it closed whether it is there or not."""
    if path:
        try:
            os.rmdir(path)
        except OSError:
            pass


def kept_back():
    """What every sandbox hides whatever else it is told, each at its real place: the account's
    logins, keys and histories and other agents' own directories (OWNERS, CODEX_HOME), Claude
    Code's own directory (claude_config), the adapters' own directory (adapters), and the places
    where the account's and the machine's services listen (SOCKETS, SERVICES, and where the
    environment says a terminal multiplexer listens), through which a program can be started
    outside the sandbox. One that does not exist needs no mount."""
    places = [Path.home() / name for name in OWNERS] + [claude_config(), pi_config(), omp_config()]
    places += [Path(root) / name for root in ("/run", "/var/run") for name in SERVICES]
    # No account number on Windows: nothing is confined there, and the list is still asked for
    # (codex_boundary.logins is, before it is known that no Codex command is rewritten).
    if hasattr(os, "getuid"):
        places += [Path(SOCKETS % os.getuid()), adapters(), agy_adapters()]
        if os.path.isabs(os.environ.get("TMUX_TMPDIR", "")):
            places.append(Path(os.environ["TMUX_TMPDIR"]) / ("tmux-%d" % os.getuid()))
    for name in ("CODEX_HOME", "PI_CODING_AGENT_SESSION_DIR", "XDG_RUNTIME_DIR", "SCREENDIR"):
        if os.path.isabs(os.environ.get(name, "")):
            places.append(Path(os.environ[name]))
    return list(dict.fromkeys(real(place) for place in places))


def listed(paths):
    """The value of PRIVATE_JSON that names ``paths``: one JSON array of them, in ASCII. A path
    arrives as it was given whatever it holds: a colon, a newline, a quote, a backslash, a space,
    a letter outside ASCII, a byte that is no text. Separated like PATH, a path with the
    separator in it arrived as two, neither of them the path: a study in a directory named by a
    time of day (``2026-11-20T15:30``) was hidden from no session."""
    return json.dumps([str(path) for path in paths])


def told(paths):
    """What names ``paths`` in a process's environment: both variables, which every writer sets
    together. PRIVATE_JSON holds each path whole (listed). PRIVATE holds them separated like
    PATH, exactly as every nanolize before wrote them: a reader of another installation that
    knows that variable alone (an adapter started by the interpreter a study or a job froze
    before an upgrade) hides what it always hid. Given the array under PRIVATE, it kept nothing
    of it, hid nothing and said nothing."""
    paths = [str(path) for path in paths]
    return {PRIVATE: os.pathsep.join(paths), PRIVATE_JSON: listed(paths)}


def taken(environment=None):
    """The variable a reader takes the private paths from (in ``environment``, this process's own
    unless given): PRIVATE_JSON when it is set, whatever it holds, and PRIVATE only without it."""
    return PRIVATE_JSON if PRIVATE_JSON in (os.environ if environment is None else environment) else PRIVATE


def _read(environment):
    """What ``environment`` names as private: the absolute paths, in the order given, and what else
    the variable that is read (taken) holds.

    PRIVATE_JSON is one JSON array of absolute paths; a value that is none is what else it holds,
    whole. PRIVATE, which is read where a writer from before set it alone, is separated like
    PATH, where an empty piece names nothing; that form cannot carry a path with the separator
    in it, and the rest of such a path, behind the separator, is then among what else the value
    holds. A value of PRIVATE that begins with "[", as no absolute path does, is an array too:
    for a while the array was written under that name."""
    environment = os.environ if environment is None else environment
    name = taken(environment)
    value = environment.get(name, "")
    if name == PRIVATE_JSON or value.startswith("["):
        try:
            items = json.loads(value)
        except (ValueError, RecursionError):
            items = None
        if not isinstance(items, list):
            return [], [value]  # no array: nothing in it can be taken for a path
    else:
        items = [item for item in value.split(os.pathsep) if item]
    paths, others = [], []
    for item in items:
        (paths if isinstance(item, str) and "\x00" not in item and os.path.isabs(item) else others).append(item)
    return paths, others


def private(environment=None):
    """The paths the job named as private (in ``environment``, this process's own unless given: in
    PRIVATE_JSON, and in PRIVATE where that is not set, see taken), normalized, in the order
    given; what is no absolute path is no path of the job's (misnamed says whether the variable
    held any such thing)."""
    paths, _ = _read(environment)
    return list(dict.fromkeys(os.path.normpath(item) for item in paths))


def misnamed(environment=None):
    """What the variable a reader takes (taken) holds beside absolute paths (in ``environment``,
    this process's own unless given), each as text; nothing, for what this module wrote.
    private leaves these out, and where one stands a path the job meant may be missing from its
    list: PRIVATE alone was set and a path in it holds the separator, or the value is no array
    of absolute paths. For a caller that must hide every path the job named or else not start:
    a Claude Code adapter refuses to start a session (runners._claude_session.sandbox)."""
    _, others = _read(environment)
    return [item if isinstance(item, str) else json.dumps(item) for item in others]


@contextlib.contextmanager
def named(paths):
    """While a job runs in this process: its private ``paths`` in the process's environment (both
    variables, told), so that the checks the job runs are kept from them (check_sandbox), here
    and on a compute node, which takes the worker's environment. What stood there before is put
    back."""
    before = {name: os.environ.get(name) for name in (PRIVATE, PRIVATE_JSON)}
    os.environ.update(told(paths))
    try:
        yield
    finally:
        for name, value in before.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


@contextlib.contextmanager
def keeping(paths):
    """While checks are started from this context: ``paths`` are private too, beside what is named
    already. In the environment that the context's children inherit (runtime_guard.inherited), not
    in the process's own: a server runs its calls in threads, and a check on a compute node gets
    the environment its request carries."""
    from . import runtime_guard

    inherited = dict(runtime_guard.inherited())
    inherited.update(told(dict.fromkeys([*private(inherited), *(os.path.normpath(path) for path in paths)])))
    with runtime_guard.inheriting_environment(inherited):
        yield


@functools.cache
def processes(program):
    """Whether the sandbox program ``program`` keeps the processes inside apart from the account's
    other ones on this machine, found by trying it: "own" (a process namespace with a /proc of its
    own: they see and signal only each other, and everything started inside ends with the
    sandbox) or "shared" (as without a sandbox: they see and can signal the account's processes).

    There is nothing between the two. A process namespace under the machine's own /proc, which is
    all that many containers allow (a /proc of which parts are covered cannot be mounted anew),
    keeps signals in, but a process then finds another process, or none, under its own number in
    /proc: a library that reads its own entry there fails (psutil does, and so every test that
    imports dask), and a check would fail in the sandbox for that alone."""
    made = tried([program, "--ro-bind", "/", "/", *PROCESSES["own"], program, "--version"])
    return "own" if made else "shared"
