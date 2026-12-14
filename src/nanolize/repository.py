# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded repository snapshots; no target module is imported or executed."""

from __future__ import annotations

import ast
import configparser
import errno
import fnmatch
import hashlib
import io
import json
import os
import posixpath
import subprocess
import threading
import tokenize
import tomllib
from pathlib import Path, PurePosixPath

from .python_analysis import analyze_python
from .rust_analysis import analyze_rust

SKIP_DIRS = {
    ".git",
    ".nanolize",
    ".lma",  # Keep legacy private state out of inspected source after the rename.
    "graphify-out",
    ".codegraph",  # an index the project's own codegraph keeps in the checkout
    ".ua",
    ".understand-anything",
    ".venv",
    "venv",
    "env",
    "node_modules",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "dist",
    "build",
    "vendor",
    ".next",
    ".tox",
    ".nox",
    "site-packages",
    "target",
}
# SKIP_DIRS names that may hold real source. nanolize never inspects, measures or rewrites
# them; a snapshot names those holding files rather than dropping them silently.
UNMEASURED_DIRS = frozenset({"build", "dist", "env", "target", "vendor", ".next"})
SOURCE_SUFFIXES = {
    ".cu",
    ".cuh",
    ".cc",
    ".cxx",
    ".hxx",
    ".css",
    ".bash",
    ".py",
    ".pyi",
    ".js",
    ".jsx",
    ".ts",
    ".tsx",
    ".mjs",
    ".cjs",
    ".go",
    ".rs",
    ".c",
    ".h",
    ".cpp",
    ".hpp",
    ".java",
    ".kt",
    ".rb",
    ".sh",
    ".metal",
}
DEPENDENCY_FILES = {
    "pyproject.toml",
    "setup.py",
    "setup.cfg",
    "Pipfile",
    "Pipfile.lock",
    "poetry.lock",
    "uv.lock",
    "package.json",
    "package-lock.json",
    "npm-shrinkwrap.json",
    "yarn.lock",
    "pnpm-lock.yaml",
    "bun.lock",
    "bun.lockb",
    "Cargo.toml",
    "Cargo.lock",
    "go.mod",
    "go.sum",
    "pytest.ini",
    "tox.ini",
    "conftest.py",
    "Makefile",
    "justfile",
}
# Two limits on how many files a snapshot holds. MAX_FILES is on the files it reads whole to look at:
# source, test and dependency files. A file of any other kind (a document, an image, a data file) is only
# hashed, and counts against MAX_ENTRIES alone, which is on every entry of a snapshot. So a repository
# with many documents or assets is refused for neither while its code fits the first.
MAX_FILES = 10000
MAX_ENTRIES = 100000
# TypeScript modules: .mts and .cts are to .ts what .mjs and .cjs are to .js. The suffix alone does not
# say what such a file is (.mts is also the suffix of a camera's video, of any size), so it is none of
# SOURCE_SUFFIXES. A snapshot takes such a file for source where the tree declares a Node package at or
# above its directory and the file is text (collect_snapshot), and everywhere else for what it always
# was: a test by its name, or a file that is only hashed. A declaration file (.d.mts, .d.cts) is source
# by this rule too, as a .d.ts and a .pyi are by their suffixes.
MODULE_SUFFIXES = frozenset({".mts", ".cts"})
SNIFFED_BYTES = 8192  # of such a file, read to tell text from a recording
LIST_SECONDS = 120  # for Git to list a working tree (ls-files with the untracked files walks every directory)
# No single-file limit: one large resource (a logo, a data file) is hashed like any other file.
# The limit is on what a snapshot reads into memory to look at: source, test and dependency files.
# Any other file (a document, an image, a video, a data file) is hashed as it is read, block by
# block, and counts nothing against it, so no amount of media keeps a source file out of a snapshot.
# Whoever reads such a file after the snapshot reads it the same way, since nothing else bounds its
# size: the source check of a binding (understanding._clean_source), the size measurement, which
# holds whole only text and of that no more than this limit (code_size.measure_code_size), and the
# export of a commit (write_commit_tree).
MAX_TOTAL_BYTES = 128 * 1024 * 1024
MAX_MESSAGES = 40  # of a snapshot's warnings, and of its notes: the words kept (its findings are all kept)
# The findings about one file that stop only a reader whose run uses the file (blocking): a Python
# file that does not parse, and a link that leads nowhere. Every other blocking finding stops every
# reader: what could not be listed, a limit, a link out of the repository or into production, a
# file that is gone, changed while it was read or could not be read, a directory where a file is
# listed, a submodule that is checked out (submodule_state).
SELECTABLE = frozenset({"unparsable", "broken_link"})


def is_private_state(name: str) -> bool:
    """Reserve current and historical dot-directory namespaces for private state."""
    return name in {".nanolize", ".lma"} or name.startswith(".nanolize-")


def is_skipped_dir(name: str) -> bool:
    return name in SKIP_DIRS or is_private_state(name)


# Inherited variables that would point git at another repository, index or object store.
GIT_LOCATION_VARIABLES = frozenset({
    "GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE", "GIT_OBJECT_DIRECTORY", "GIT_COMMON_DIR",
    "GIT_ALTERNATE_OBJECT_DIRECTORIES", "GIT_NAMESPACE", "GIT_PREFIX",
    "GIT_DISCOVERY_ACROSS_FILESYSTEM", "GIT_CEILING_DIRECTORIES",
    # How a repository nanolize makes stores its references: as the settings say, not as the caller's
    # shell says, so that one made to be read as files (rewrite.init_authoring_repository) is.
    "GIT_DEFAULT_REF_FORMAT",
})


# Where the repository of a tree is, by the repository's own word
#
# Git reads a repository's settings before it does anything, and a setting can name a program Git
# starts (a filter that converts a file when it is added or compared, a signing program, the
# transport of a remote) or another working tree to read and write (core.worktree). Git finds the
# repository of a tree from the tree's ``.git`` entry. In a tree that code under test writes (a
# job's worktree, the original's sealed worktree, a tree tests are designed in) that entry is the
# code's to make: one that names, or is, a repository of its own would have nanolize's next Git
# command there run with that repository's settings, outside the sandbox the code itself ran in.
#
# So for such a tree nanolize does not let Git find the repository. It finds it from the other
# side: a repository lists its worktrees (``worktrees/<name>/gitdir`` holds the path of that
# worktree's ``.git`` entry, written by Git when the worktree was added), and the entry that names
# the tree is the tree's Git directory, which every command is then given outright. What the tree
# says of itself is not what Git is given. The repositories asked are ones the tree's code cannot write:
#
# - the one beside the tree, ``<tree>.git`` (leaf_test_design makes a designer's tree that way);
# - the one of the job the tree belongs to: a job's directory holds its record (config.json), which
#   names that directory and the checkout the job's worktrees were added to.
#
# A tree neither of them lists is run as before (the owner's checkout, a plain export nanolize
# committed itself): there Git finds the repository in the tree. That is only ever said of a tree
# whose repositories could be read: a record or a worktree list that is there and cannot be read
# raises, so that no error of the file system turns into Git finding the repository by itself.
#
# A checkout's own files can hold a repository too, settings and all: a clone brings whatever was
# committed. What no commit can hold is a ``.git`` entry, so that is what tells the two apart:
#
# - inside a checkout the place beside a directory is the checkout's own, so of a repository there
#   that lists a tree, the tree has to say the same: its ``.git`` entry names that repository;
# - where Git is left to find the repository, it takes the first directory from the tree upward
#   that has a ``.git`` entry or is a repository itself (HEAD with objects and refs, or with a
#   pointer to them: a bare one), so none of the second kind may come first (nanolize names a bare
#   repository of its own outright).
#
# Where either fails, Git is not run in the tree at all.
#
# A tree that Git is told to copy from (clone, fetch) it takes by the tree's ``.git`` entry, else as a
# repository itself or as the one beside it. So a tree is named to it by its Git directory, or by itself
# where it has that entry (a checkout's own is a repository), or not at all (git_source).
_ABSENT = (FileNotFoundError, NotADirectoryError)  # there is nothing at the path: the one failure that means "none"
_RECORDS: dict = {}  # a job's config.json -> (what the file was when read, its repository's Git directory or None)
_LISTED: dict = {}   # (a repository's Git directory, a tree) -> the directory of it that named the tree last time
JOB_DEPTH = 3        # a job's trees lie at most this deep in its directory (attempts/<n>/worktree)


def checkout_root(project, subdir):
    """Walk back from the project by its Git-relative directory."""
    checkout = Path(project)
    for _ in Path(subdir).parts:
        checkout = checkout.parent
    return checkout


def _shared_directory(checkout) -> Path | None:
    """The Git directory that holds the worktree list of the checkout ``checkout``: its own, or
    the one of the repository it is itself a worktree of. Read from the checkout, so Git is given it
    only for one that no code under test writes (the checkout a job was started on); of another it is
    only compared (git_directory). None when it has none."""
    marker = Path(checkout) / ".git"
    try:
        if marker.is_dir():
            own = marker
        else:
            text = marker.read_text(encoding="utf-8", errors="replace")
            if not text.startswith("gitdir:"):
                return None
            own = Path(checkout, text[len("gitdir:"):].strip())
        pointer = own / "commondir"
        if pointer.is_file():
            own = own / pointer.read_text(encoding="utf-8", errors="replace").strip()
    except _ABSENT:
        return None
    own = Path(os.path.realpath(own))
    return own if _holds_repository(own) else None


def _holds_repository(directory) -> bool:
    return (Path(directory) / "HEAD").is_file() and (Path(directory) / "objects").is_dir()


def _job_repository(tree: Path) -> Path | None:
    """The Git directory of the repository that the job holding ``tree`` works on, from the job's
    own record: the nearest ``config.json`` at most JOB_DEPTH levels above the tree that names its
    own directory as ``job_dir`` and a checkout as ``root``. None for a tree of no job."""
    for directory in list(tree.parents)[:JOB_DEPTH]:
        record = directory / "config.json"
        try:
            status = os.stat(record)
        except (*_ABSENT, PermissionError):  # none there, or in a directory this account cannot look into: no job of its
            continue
        mark = (status.st_mtime_ns, status.st_size, status.st_ino)
        known = _RECORDS.get(str(record))
        if known is None or known[0] != mark:
            found = None
            try:
                data = json.loads(record.read_bytes())  # one that cannot be read raises: see above
            except ValueError:
                data = None  # some other program's file of that name
            if (isinstance(data, dict) and isinstance(data.get("job_dir"), str)
                    and isinstance(data.get("root"), str) and os.path.realpath(data["job_dir"]) == str(directory)):
                checkout = checkout_root(data["root"], data.get("project_subdir", ""))
                found = _shared_directory(checkout)
            if len(_RECORDS) > 256:
                _RECORDS.clear()
            known = _RECORDS[str(record)] = (mark, found)
        if known[1] is not None:
            return known[1]
    return None


def _listed(shared: Path, tree: Path) -> Path | None:
    """The directory ``<shared>/worktrees/<name>`` whose ``gitdir`` file names the ``.git`` entry
    of ``tree``, or None. The path in that file is compared as written, its directory through
    every link: what stands at the tree's ``.git`` now (a link, a directory) is never followed."""
    marker = os.path.join(str(tree), ".git")

    def names(own):
        try:
            text = os.fsdecode((Path(own) / "gitdir").read_bytes()).strip()
        except _ABSENT:
            return False  # an entry Git has not finished, or has pruned
        if not text:
            return False
        text = text if os.path.isabs(text) else os.path.join(str(own), text)  # worktree.useRelativePaths
        return os.path.join(os.path.realpath(os.path.dirname(text)), os.path.basename(text)) == marker

    key = (str(shared), str(tree))
    known = _LISTED.get(key)
    if known is not None and names(known):
        return known
    _LISTED.pop(key, None)
    try:
        with os.scandir(shared / "worktrees") as found:
            entries = sorted(entry.path for entry in found if entry.is_dir(follow_symlinks=False))
    except _ABSENT:
        return None  # a repository without worktrees
    for path in entries:
        if names(path):
            if len(_LISTED) > 1024:
                _LISTED.clear()
            _LISTED[key] = Path(path)
            return Path(path)
    return None


OWN_BRANCH = "nanolize"  # the branch a repository that nanolize makes beside a tree is made with


def repository_beside(tree) -> Path:
    """Where the repository of a tree that nanolize makes for code under test lies: beside the tree."""
    tree = Path(tree)
    return tree.parent / (tree.name + ".git")


def _own_branch(repository: Path) -> bool:
    try:
        return (repository / "HEAD").read_text(encoding="utf-8", errors="replace").strip() == "ref: refs/heads/" + OWN_BRANCH
    except OSError:
        return False


def made_by_nanolize(tree) -> bool:
    """Whether ``tree`` is, or lies in, one nanolize made from a commit, and no checkout of its
    owner's: a worktree of a job (the job's own record names its repository, which lists it), or the
    worktree of a repository nanolize made beside it. A checkout can itself be a worktree of a
    repository that lies beside it under its name with ``.git`` appended; a repository nanolize
    makes there is told from that one by the branch it is made with (OWN_BRANCH)."""
    own, checkout = _git_binding(tree)
    beside = repository_beside(checkout)
    return own is not None and (own.parent.parent != beside or _own_branch(beside))  # the first: named by a job's record


JOB_WORKTREES = {"worktree", "original-worktree", "scope-baseline"}  # what nanolize calls the worktrees of a job
DESIGN_TREES = {"tree", "original"}                                  # and the trees it makes a repository beside


def _git_binding(tree):
    """The Git directory of the worktree ``tree`` is or lies in, and that worktree, where a repository
    that the worktree's code cannot write lists it (see above); else None and the tree. Above the tree
    only a directory under a name nanolize gives a worktree is asked about (JOB_WORKTREES: the job's
    repository; DESIGN_TREES: one nanolize made beside it), the outermost first and as the path names
    it before as the path resolves: whatever lies inside one, a repository, a job's record or a link,
    is its code's to make, while the owner's own checkout holds the trees of a job. Raises where the
    repository beside the worktree may have come with a checkout and the worktree does not name it."""
    named, tree = Path(os.path.abspath(tree)), Path(os.path.realpath(tree))
    linked = [Path(os.path.realpath(path)) for path in reversed(named.parents)] if named != tree else []
    for checkout in (*linked, *reversed(tree.parents), tree):
        here, beside = checkout == tree, repository_beside(checkout)
        for shared in (beside if (here or checkout.name in DESIGN_TREES) and _holds_repository(beside)
                       and not beside.is_symlink() else None,
                       _job_repository(checkout) if here or checkout.name in JOB_WORKTREES else None):
            if shared is None or str(shared).startswith(str(checkout) + os.sep):
                continue
            own = _listed(shared, checkout)
            if own is None or not here and shared == beside and not _own_branch(beside):
                continue
            if (shared == beside and any(os.path.lexists(above / ".git") for above in beside.parents)
                    and _shared_directory(checkout) != beside):
                raise RuntimeError("Git is not run in " + str(tree) + ": the repository beside " + str(checkout) +
                                   " lies inside a checkout and lists the directory, which does not name that repository")
            return own, checkout
    return None, tree


def git_directory(tree) -> Path | None:
    """The Git directory for the worktree containing ``tree``, if a repository that the tree's code
    cannot write lists that worktree (see above). Otherwise None, so Git finds the repository itself.
    Raises where _git_binding does."""
    return _git_binding(tree)[0]


def git_worktree(tree) -> Path:
    """The checked-out tree of a managed Git workspace, even when asked from a project in it; the tree
    as it was asked for where _git_binding raises: a check is still run in such a tree, and a Git that is
    run on this answer is refused in turn."""
    try:
        return _git_binding(tree)[1]
    except RuntimeError:
        return Path(os.path.abspath(tree))


def git_source(tree) -> Path | None:
    """What names the repository of ``tree`` to a Git that copies from it (clone, fetch): its Git
    directory (git_directory), else the tree where it has a ``.git`` entry, else None (see above)."""
    return git_directory(tree) or (Path(tree) if os.path.lexists(Path(tree, ".git")) else None)


def _found_by_git(tree: Path, contained: bool) -> None:
    """Raise where Git, left to find the repository of ``tree``, would take a directory that is a
    repository itself and has no ``.git`` entry (see above); ``contained``: it looks at the tree alone."""
    for directory in (tree,) if contained else (tree, *tree.parents):
        if os.path.lexists(directory / ".git"):
            return
        has = lambda name: os.path.lexists(directory / name)
        if has("HEAD") and (has("commondir") or has("objects") and has("refs")):  # what Git takes for one
            raise RuntimeError("Git is not run in " + str(tree) + ": it would take " + str(directory) +
                               ", a repository without a .git entry, for the tree's repository")


# What keeps a Git command from starting Git's own maintenance when it is done (``git maintenance run --auto``,
# ``git gc --auto`` before Git 2.29): packing the objects again and pruning loose ones, packing the references,
# expiring reflogs, and dropping the worktrees whose folders have been gone for longer than the repository's
# gc.worktreePruneExpire. The second switches off whatever tasks a repository's maintenance.strategy names;
# the first is all an older Git knows.
NO_MAINTENANCE = ("-c", "gc.auto=0", "-c", "maintenance.auto=false")


def run_git(root: Path, *args: str, timeout: float = 60, contained: bool = False,
            input: bytes | None = None, fetches: bool = True, output=None,
            plain_words: bool = False) -> subprocess.CompletedProcess:
    """Run git on ``root`` itself: no hooks, no fsmonitor, no optional locks, none of Git's own
    maintenance, bounded in time, and with no inherited variable redirecting it elsewhere.
    ``contained`` also stops git from finding a repository above ``root``. Output stays bytes.
    ``output`` is an open file that Git writes its standard output into instead (a blob of any
    size, which is then never held in memory: write_commit_tree); the result's ``stdout`` is None.

    ``fetches`` false is for a caller that only reads what a repository holds, and reads
    repositories it did not make (the finder of performance claims and the claim check). A
    repository can call itself a partial clone: Git then fetches an object it lacks from the
    promisor remote, and the program that serves a remote is one the repository's own
    configuration names (``uploadpack``, ``core.sshCommand``, a credential helper). For such a
    caller Git fetches nothing and is allowed no transport: GIT_NO_LAZY_FETCH for a Git that
    knows it, protocol.allow=never, and GIT_ALLOW_PROTOCOL with no protocol in it, which Git
    takes for the whole policy and which so holds against a ``protocol.<name>.allow`` of the
    repository's configuration too (an older Git, which does not know the first, would
    otherwise fetch). That older Git still starts its fetch. Every transport that has a name
    is refused there. The one that GIT_ALLOW_PROTOCOL without a protocol in it still allows is
    the remote helper that has no name (``git remote-``): Git has no such program, so only an
    alias of the repository's could be one. And before the fetch reaches its transport it can
    read the tips of the repository's alternates, with the program that
    ``core.alternateRefsCommand`` names. The command line sets both to nothing. An object
    that is missing is then what it is: Git fails. Every other caller leaves it true, and Git
    is run for it as it always was.

    Where a repository outside ``root`` lists it as its worktree (git_directory), Git is given
    that Git directory and ``root`` as the working tree, and reads nothing the tree says of its
    repository. Raises where the repository Git would be run with may have come with a checkout's
    files (see above).

    The repository is often the user's: a job's worktrees are worktrees of it, and what a job
    commits lies in its object store. After a commit, a merge or a fetch Git starts its own
    maintenance once the repository is over its thresholds (NO_MAINTENANCE). That is the user's
    to start, with a commit of their own; no command of nanolize's starts it, in any repository."""
    environment = {key: value for key, value in os.environ.items() if key not in GIT_LOCATION_VARIABLES}
    if contained:
        environment["GIT_CEILING_DIRECTORIES"] = str(Path(root).resolve().parent)
    if not fetches:
        environment.update(GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    if plain_words:  # for a caller that reads what Git says of a failure: in Git's own words, in no translation
        environment.update(LC_ALL="C", LANGUAGE="C")
    own, checkout = _git_binding(root)
    if own is None:
        _found_by_git(Path(os.path.realpath(root)), contained)
    place = [] if own is None else ["--git-dir", str(own), "--work-tree", str(checkout)]
    return subprocess.run(
        ["git", "--no-optional-locks", "-c", "core.fsmonitor=false",
         "-c", "core.hooksPath=" + os.devnull,
         *(() if fetches else ("-c", "protocol.allow=never", "-c", "core.alternateRefsCommand=", "-c", "alias.remote-=")),
         *NO_MAINTENANCE, *place, "-C", str(root), *args],
        stdout=subprocess.PIPE if output is None else output, stderr=subprocess.PIPE,
        timeout=timeout, env=environment, input=input,
    )


def fingerprint(data: bytes, link_target: str | None = None) -> str:
    """A snapshot file's sha256: a symlink binds its link text as well as the target bytes."""
    if link_target is not None:
        data = b"symlink\0" + os.fsencode(link_target) + b"\0" + data
    return hashlib.sha256(data).hexdigest()


def dangling_link_fingerprint(root: Path, rel: str) -> str | None:
    """The fingerprint of the link ``rel`` of ``root`` that leads nowhere: of its text, as the entry
    of a link binds it (fingerprint), where the text is relative and names a place inside ``root``
    by its own words, with no other link on the way there. None for an absolute text and for one
    that leads out of the repository or through another link: what such a link reaches differs
    from one machine to the next, so no reader may take two of them for one finding
    (capabilities.candidate_uses)."""
    try:
        text = os.readlink(root / rel)
    except OSError:
        return None
    if not text or os.path.isabs(text):
        return None
    place = root
    for part in (*Path(rel).parts[:-1], *Path(text).parts):  # the link's own directories, then its text
        place = place.parent if part == ".." else place / part
        if not place.is_relative_to(root) or place.is_symlink():
            return None
    return fingerprint(b"", text)


def _hashed(stream, link_target: str | None, size: int) -> tuple[int, str]:
    """``(bytes read, sha256)`` of an open file, read block by block and never held whole: the
    fingerprint that ``fingerprint`` gives of the same bytes. Reading stops once more than ``size``
    bytes came, which says that the file grew."""
    digest = hashlib.sha256(b"" if link_target is None else b"symlink\0" + os.fsencode(link_target) + b"\0")
    read = 0
    while read <= size:
        block = stream.read(1024 * 1024)
        if not block:
            break
        read += len(block)
        digest.update(block)
    return read, digest.hexdigest()


# What write_commit_tree holds of a commit in memory at once: the blobs that one ``git cat-file --batch``
# answers with. A larger blob is written by Git itself, straight into its file.
BATCH_BYTES = 32 * 1024 * 1024


def write_commit_tree(repository: Path, commit: str, destination: Path, *, timeout: float = 120,
                      project_only: bool = False) -> None:
    """Write ``commit``'s files byte for byte under ``destination``.

    ``git archive`` would apply the tree's export-ignore and export-subst attributes.
    Symlinks keep their link text; a submodule is the empty directory a checkout has for one that
    was not fetched, as in an archive.
    With ``project_only``, write paths relative to the directory ``repository`` inside the checkout.
    Each Git command is bounded by ``timeout`` seconds.

    No more than BATCH_BYTES of the commit's files are held in memory at once, whatever the commit
    holds: a snapshot takes files of any size that are neither source, tests nor dependency files
    (MAX_TOTAL_BYTES), and several exports are written at once (leaf_test_validity). The files are
    read in batches of that many bytes, in the tree's order, and a file larger than a batch is
    written by Git into its place.
    """
    def git(*args, data=b"", output=None):
        result = run_git(Path(repository), *args, timeout=timeout, input=data, output=output)
        if result.returncode:
            raise RuntimeError("Git operation failed: " + result.stderr.decode("utf-8", errors="replace"))
        return result.stdout

    def place(path):
        if {"..", ".git"} & set(Path(path).parts) or Path(path).is_absolute():
            raise ValueError("Unsafe path in the commit tree")
        target = Path(destination) / path
        target.parent.mkdir(parents=True, exist_ok=True)
        return target

    def write(batch):
        data = git("cat-file", "--batch", data=b"".join(sha + b"\n" for _, sha, _, _ in batch))
        offset = 0
        for mode, _, _, path in batch:
            target = place(path)
            header = data.index(b"\n", offset)
            size = int(data[offset:header].split()[2])
            content, offset = data[header + 1:header + 1 + size], header + 2 + size
            if mode == b"120000":
                os.symlink(os.fsdecode(content), target)
            else:
                target.write_bytes(content)
                target.chmod(0o755 if mode == b"100755" else 0o644)

    scope = () if project_only else ("--full-tree",)
    entries = [entry.split(b"\t", 1) for entry in
               git("ls-tree", "-r", "-l", "-z", *scope, commit).split(b"\0") if entry]
    blobs = [(meta.split()[0], meta.split()[2], int(meta.split()[3]), os.fsdecode(path)) for meta, path in entries
             if meta.split()[1] == b"blob"]
    for meta, path in entries:
        if meta.split()[1] == b"commit":
            place(os.fsdecode(path)).mkdir(exist_ok=True)
    batch, held = [], 0
    for blob in blobs:
        mode, sha, size, path = blob
        if batch and (held + size > BATCH_BYTES):
            write(batch)
            batch, held = [], 0
        if size > BATCH_BYTES and mode != b"120000":  # a link's text is read like a small file
            target = place(path)
            with target.open("wb") as stream:
                git("cat-file", "blob", os.fsdecode(sha), output=stream)
            target.chmod(0o755 if mode == b"100755" else 0o644)
            continue
        batch.append(blob)
        held += size
    if batch:
        write(batch)


COMPILED_RUNTIME = ".nanolize-compiled"  # in a tree: where the verifier builds its compiled checks (private state by its name)


def commit_plain_tree(tree: Path, *, timeout: float = 120) -> None:
    """Make the plain directory ``tree`` a Git repository of its own: one commit that holds every
    file in it byte for byte, ignored ones included, with a clean working tree.

    For a private export a check runs in: a program that asks Git for the tracked files or for the
    head (a test harness, a packaging backend) finds there what it finds in a checkout. The
    repository shares nothing with the one the files came from: no history, no object store, no
    remote. No attribute of the tree converts or filters what is stored, and no hook, signing or
    housekeeping runs. Each Git command is bounded by ``timeout`` seconds.
    """
    def git(*args):
        result = run_git(Path(tree), "-c", "commit.gpgsign=false", "-c", "user.name=nanolize",
                         "-c", "user.email=nanolize@localhost", "-c", "core.autocrlf=false",
                         "-c", "init.defaultBranch=nanolize", "-c", "gc.auto=0", "-c", "maintenance.auto=false",
                         *args, timeout=timeout, contained=True)
        if result.returncode:
            raise RuntimeError("Git " + args[0] + " failed: " + result.stderr.decode("utf-8", errors="replace")[:500])

    git("init", "--quiet", "--template=")  # the branch by configuration: a Git before 2.28 has no option for it
    # The highest-precedence attributes: the tree's own .gitattributes changes no stored byte and runs no filter.
    information = Path(tree) / ".git" / "info"
    information.mkdir(exist_ok=True)
    (information / "attributes").write_text("* -text -filter -ident -working-tree-encoding\n", encoding="utf-8")
    # The directory in which the verifier builds a tree's compiled checks (nanolize.compiled's RUNTIME) is no file
    # of the tree: where a tree has one when it is committed (a knockout's marks, an earlier build), the commit
    # leaves it out, and it stays beside the commit as what a build leaves in a checkout stays. A tree without
    # one is added by the command it always was.
    runtime = [":(exclude,top)" + COMPILED_RUNTIME] if os.path.lexists(Path(tree) / COMPILED_RUNTIME) else []
    git("add", "--all", "--force", "--", ".", *runtime)
    git("commit", "--quiet", "--no-verify", "--allow-empty", "-m", "nanolize export")
    # Read now, before anything runs in the tree: afterwards its repository is the code's to write.
    listed = run_git(Path(tree), "ls-files", "-z", timeout=timeout, contained=True)
    if listed.returncode:
        raise RuntimeError("Git ls-files failed: " + listed.stderr.decode("utf-8", errors="replace")[:500])
    names = frozenset(name.decode("utf-8", "surrogateescape") for name in listed.stdout.split(b"\0") if name)
    with _COMMITTED_LOCK:  # exports are committed from several threads at once (leaf_test_validity)
        if len(_COMMITTED) > 64:
            for known in [path for path in list(_COMMITTED) if not os.path.isdir(path)]:
                _COMMITTED.pop(known, None)
        _COMMITTED[os.path.realpath(tree)] = names


_COMMITTED: dict = {}  # a plain tree this process committed (commit_plain_tree) -> the paths of that commit
_COMMITTED_LOCK = threading.Lock()


def committed(tree) -> frozenset | None:
    """The paths of the one commit commit_plain_tree made of ``tree`` in this process, or None for
    any other tree. The tree's repository lies in the tree, where the code that runs there can
    write it, so after the commit nanolize asks this and not Git what the tree tracks."""
    return _COMMITTED.get(os.path.realpath(tree))


class GitTimeout(Exception):
    """Git did not answer within the time a snapshot gives it."""


def _git(root: Path, *args: str, warnings: list[str] | None = None, timeout: float = 20) -> str | None:
    try:
        result = run_git(root, *args, timeout=timeout)
    except subprocess.TimeoutExpired:
        raise GitTimeout("Git did not answer `git %s` within %d seconds" % (args[0] if args else "", timeout)) from None
    if result.returncode != 0:
        return None
    if warnings is not None and result.stderr:
        warnings.append(
            "Git inventory warning: "
            + result.stderr.decode("utf-8", errors="replace").strip()[:500]
        )
    decoded = os.fsdecode(result.stdout)
    return decoded if args and args[0] == "ls-files" else decoded.strip()


# A directory of one of these names holds tests, and so does everything below it.
TEST_DIRECTORIES = frozenset({"test", "tests", "tests-unit", "fixtures", "__tests__", "testdata", "spec"})


# What a test run of a Node project loads beside its test files, by name: the setup file of vitest or jest
# (the names their documents and the usual templates give one), and below a directory named __mocks__ what
# jest and vitest put in a module's place, with the data beside it. Such a file decides what every test
# meets (it can stand in for the code under test, or skip the tests), as a conftest.py does, and is a test
# file as that is one: frozen with the tests, and no production source that a capability owns and an author
# rewrites. That holds in a tree that declares a Node package at or above the file and nowhere else
# (setup_test, asked by a snapshot): a name says nothing of a file in a project of another language, where
# a file so named, and whatever lies below a directory so named, is what it always was (classify).
SETUP_PREFIXES = ("vitest.setup.", "jest.setup.", "setupTests.", "setup-tests.", "test-setup.")
SETUP_SUFFIXES = (".ts", ".tsx", ".mts", ".cts", ".js", ".jsx", ".mjs", ".cjs")
MOCK_DIRECTORIES = frozenset({"__mocks__"})
MOCK_SUFFIXES = SETUP_SUFFIXES + (".json",)  # Node's source, and the data a mock is made of
# Where the configuration of vitest or jest names files it runs before the tests, and the files at a
# tree's root that may hold it (configured_setup_files).
SETUP_KEYS = ("setupFiles", "globalSetup", "setupFilesAfterEnv", "setupFilesAfterEach")
SETUP_CONFIGURATIONS = ("vitest.config.*", "vite.config.*", "vitest.workspace.*", "jest.config.*", "package.json")
PROJECT_KEYS = ("projects", "workspace")  # the lists of a configuration whose entries are projects of their own
MAX_CONFIGURATION_BYTES = 512 * 1024  # of one such file that is read


def setup_file(path: str) -> bool:
    """Whether ``path`` has the name of a file that a Node project's test run loads beside its tests: one
    named as a setup file (SETUP_PREFIXES) with a suffix of Node's source, or a file of Node's source or
    of data (MOCK_SUFFIXES) below a ``__mocks__`` directory. The name alone makes no test: setup_test."""
    p = PurePosixPath(path)
    name = p.name.lower()
    return (p.name.startswith(SETUP_PREFIXES) and name.endswith(SETUP_SUFFIXES)
            or any(part in MOCK_DIRECTORIES for part in p.parts[:-1]) and name.endswith(MOCK_SUFFIXES))


def _below(name: str, packages) -> bool:
    """Whether the file ``name`` lies at or below one of the directories ``packages`` (node_packages)."""
    return bool(({""} | {parent.as_posix() for parent in PurePosixPath(name).parents if parent.as_posix() != "."})
                & set(packages))


def setup_test(name: str, packages) -> bool:
    """Whether the file ``name`` is a test by the setup rule: it has such a name (setup_file) in a tree
    that declares a Node package at or above it (``packages``: node_packages of the tree's files). A
    snapshot asks this and holds the answer as the file's kind; integration asks it of an author's file."""
    return bool(packages) and setup_file(name) and _below(name, packages)


def _written_setup(text: str, name: str, keys=SETUP_KEYS) -> tuple:
    """What a configuration file of vitest or jest writes under SETUP_KEYS (or the keys ``keys``): ([(a string, the root it is
    resolved from)], whether it names setup files that cannot be placed). A string is the one after
    the key or an element of the list after it. Its root is the plain string under ``root`` in the same
    object, or in the object whose ``test`` that object is, from which vitest resolves a project's
    setup files; '' where there is none. In an entry of a ``projects`` or ``workspace`` list, and in a
    workspace file, a key without such a root cannot be placed: its strings are not taken. Read from
    the file's tokens; nothing is run."""
    from . import es_modules
    try:
        module = es_modules._Module(text, name)
    except (ValueError, RecursionError, MemoryError):
        return [], False
    tokens, close, found, unplaced = module.tokens, module.close, [], False
    parent, opened, closing = {}, [], {end: start for start, end in close.items()}
    for index in range(len(tokens)):
        if index in closing and opened and opened[-1] == closing[index]:
            opened.pop()
        parent[index] = opened[-1] if opened else None
        if index in close:
            opened.append(index)

    def key(index, *names):
        return (tokens[index][0] in ("name", "string") and tokens[index][1] in names
                and index + 1 < len(tokens) and tokens[index + 1][:2] == ("punct", ":"))

    def root_of(brace):
        """The plain string under ``root`` directly in the object that opens at ``brace``, or None."""
        if brace is None or tokens[brace][:2] != ("punct", "{"):
            return None
        j = brace + 1
        while j < close[brace]:
            if key(j, "root") and tokens[j + 2][0] == "string" and tokens[j + 3][:2] in (("punct", ","), ("punct", "}")):
                return tokens[j + 2][1]
            j = close[j] + 1 if j in close else j + 1
        return None

    def in_project(brace):
        while brace is not None:
            if tokens[brace][:2] == ("punct", "[") and brace >= 2 and key(brace - 2, *PROJECT_KEYS):
                return True
            brace = parent[brace]
        return False

    workspace = fnmatch.fnmatchcase(PurePosixPath(name).name, "vitest.workspace.*")
    for index in range(len(tokens)):
        if not key(index, *keys) or index + 2 >= len(tokens):
            continue
        value, brace = index + 2, parent[index]
        base = root_of(brace)
        if base is None and brace is not None and brace >= 2 and key(brace - 2, "test"):
            base = root_of(parent[brace])
        written = []
        if tokens[value][0] == "string":
            written.append(tokens[value][1])
        elif tokens[value][:2] == ("punct", "[") and value in close:
            j = value + 1
            while j < close[value]:
                if (tokens[j][0] == "string" and tokens[j - 1][:2] in (("punct", "["), ("punct", ","))
                        and tokens[j + 1][:2] in (("punct", ","), ("punct", "]"))):
                    written.append(tokens[j][1])
                j = close[j] + 1 if j in close else j + 1  # what an element holds in brackets is no element
        if base is None and (workspace or in_project(brace)):
            unplaced = unplaced or bool(written) or tokens[value][0] != "string"
            continue
        found += [(item, base or "") for item in written]
    return found, unplaced


def configured_setup_files(root, names, unplaced=None, keys=SETUP_KEYS) -> set:
    """The files of the tree at ``root`` (``names``: its files) that the test configuration at its root names
    as files to run before the tests: what a vitest, vite or jest configuration file there, or ``jest`` in
    its package.json, writes under SETUP_KEYS. A snapshot holds such a file as a test, like one that is a
    setup file by its name (setup_test).

    The configuration is read as it is written and never run. Seen is a name that is a plain string
    directly under the key, alone or as an element of a list: a path with or without ``./`` or jest's
    ``<rootDir>/`` and without its suffix, from the root of the tree or, where the object that holds the
    key (or the one whose ``test`` it is) has a plain string under ``root``, from there, as vitest
    resolves the setup files of a project it is given inline. A name without a suffix and without a
    directory is a package, and one that names a directory is none.

    Not seen: a list or a name that is computed or imported (a variable, a spread, ``path.resolve(...)``,
    a template, a pattern of files), what another file the configuration extends or merges in names, the
    configuration of a workspace's package below the root, and the files a setup file imports itself,
    which stay what their own names make them. The setup files of an entry of a ``projects`` or
    ``workspace`` list that has no plain ``root`` are not taken either, since the text does not say where
    they lie: ``unplaced``, a list, is given the name of each configuration file that has such an entry,
    for a note. ``keys``: the keys that are read, where a caller asks for others than SETUP_KEYS (the scope
    check also reads ``runner``; what a snapshot holds as a test is by SETUP_KEYS alone)."""
    from . import es_modules
    root, names, found = Path(root), names if isinstance(names, (set, frozenset, dict)) else set(names), set()
    for name in sorted(name for name in names if "/" not in name
                       and any(fnmatch.fnmatchcase(name, pattern) for pattern in SETUP_CONFIGURATIONS)):
        path = root / name
        try:
            if path.is_symlink() or not path.is_file() or path.stat().st_size > MAX_CONFIGURATION_BYTES:
                continue
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError):
            continue
        if name.endswith(".json"):
            try:
                data = json.loads(text)
            except (ValueError, RecursionError):
                continue
            if name == "package.json":
                data = data.get("jest") if isinstance(data, dict) else None
            values = [data.get(key) for key in keys] if isinstance(data, dict) else []
            written = [(item, "") for value in values for item in ([value] if isinstance(value, str) else
                                                                   value if isinstance(value, list) else [])
                       if isinstance(item, str)]
            entries = data.get("projects") if isinstance(data, dict) else None
            missed = isinstance(entries, list) and any(
                isinstance(entry, dict) and any(key in entry for key in SETUP_KEYS) for entry in entries)
        else:
            written, missed = _written_setup(text, name, keys)
        if missed and unplaced is not None:
            unplaced.append(name)
        for item, base in written:
            item, base = item.replace("\\", "/"), base.replace("\\", "/")
            item = item[len("<rootDir>/"):] if item.startswith("<rootDir>/") else item
            if not item or item.startswith("/") or base.startswith("/"):
                continue
            if not es_modules.is_relative(item) and "/" not in item and not item.lower().endswith(SETUP_SUFFIXES):
                continue  # a package (jest-canvas-mock), which a run resolves before a path
            written_as = posixpath.normpath(posixpath.join(base, item))
            if written_as in (".", "..") or written_as.startswith("../"):
                continue
            target = es_modules.resolve("./" + written_as, "", names)
            if target is not None and (target == written_as or target.startswith(written_as + ".")
                                       or posixpath.splitext(target)[0] == posixpath.splitext(written_as)[0]):
                found.add(target)  # the file at that path, not the index file of a directory there
    return found


def in_test_directory(path: str) -> bool:
    """Whether a part of ``path`` names a directory of tests (TEST_DIRECTORIES): the path of a
    directory, or of a file together with its directories. A name that merely starts like a test
    (pkg/test_support) names none."""
    return any(part.lower() in TEST_DIRECTORIES for part in PurePosixPath(path).parts)


# The name of the directory a design writes a leaf's files into: ``tests/nanolize_contracts/``, or a directory of
# this name beside the project's own tests where its test runner collects no file of the first
# (leaf_assignment.DESIGNED_DIRECTORY is this name; leaf_test_design.places).
DESIGNED_DIRECTORY = "nanolize_contracts"


def designed_benchmark(path: str) -> bool:
    """Whether ``path`` is named as a benchmark file of an ES module that a design wrote: under the name the
    table of languages gives one (``bench_<stem>.timed.ts``, ``.js`` under Jest), directly in a leaf's
    directory, directly below a directory named DESIGNED_DIRECTORY.

    Such a file is the verifier's as a designed test is, wherever its leaf's files stand. Under
    ``tests/nanolize_contracts/`` every reader takes it for a test by its directory. In a project whose test
    runner collects only beside the source, a leaf's designed files stand there (leaf_test_design.places):
    its test files are tests by their names (``.test.``), and a benchmark file's name is none on purpose (no
    test runner collects it: es_bench). By its name alone it would be source: production code of the plan
    that no capability owns, counted in the size that is measured, and a file an author may write."""
    parts = PurePosixPath(path).parts
    if len(parts) < 3 or parts[-3] != DESIGNED_DIRECTORY or not parts[-2].replace("_", "").isalnum() \
            or parts[-2] != parts[-2].lower():
        return False
    from . import languages
    return languages.designed(parts[-1]) == (languages.NODE, "benchmark")


def classify(path: str) -> str:
    p = Path(path)
    if (
        in_test_directory(path)
        or p.name.startswith("test_")
        or ".test." in p.name
        or ".spec." in p.name
        or p.name.endswith(("_test.py", "_test.go", "_spec.rb", "Test.java", "Tests.java", "Test.kt",
                            "_test.cc", "_test.cpp", "_unittest.cc"))
        or p.name == "conftest.py"
        or DESIGNED_DIRECTORY in path and designed_benchmark(path)
    ):
        return "test"
    if (
        p.name in DEPENDENCY_FILES
        or p.name.startswith("requirements")
        and p.suffix in {".txt", ".in"}
        or p.name in {".python-version", ".node-version", ".nvmrc", ".tool-versions"}
    ):
        return "dependency"
    return "source" if p.suffix.lower() in SOURCE_SUFFIXES else "other"


# How the name of a test file starts that a conversion wrote for the tests it recovered from a
# left-out check (recovered_tests): beside the original test file, wherever that lies.
RECOVERED_TEST_PREFIX = "test_nanolize_recovered_"


def recovered_test(path: str) -> bool:
    """Whether ``path`` is named as a conversion names the test files it writes
    (``test_nanolize_recovered_<the original's name>.py``). Such a file is a test by its own word,
    wherever it lies and whatever it imports: the rule that takes a nested ``test_*.py`` without
    a pytest or unittest import for production source (capabilities._test_file) does not hold
    for it. It is written beside the test file it comes from, which may lie beside the source
    and assert without importing either; taken for source, its commit would change what a
    graph of the source is bound to, and it would be production code that no capability owns."""
    name = PurePosixPath(path).name
    return name.startswith(RECOVERED_TEST_PREFIX) and name.endswith(".py")


# The files pytest reads its configuration from at a repository's root, first found first, and where in
# each the settings stand (a pyproject.toml or a pytest.toml table; an INI section).
_PYTEST_CONFIGURATION = (("pytest.toml", None), (".pytest.toml", None), ("pytest.ini", "pytest"), (".pytest.ini", "pytest"),
                         ("pyproject.toml", None), ("tox.ini", "pytest"), ("setup.cfg", "tool:pytest"))


# How pytest names a test class and a test function or method where its configuration says nothing
# (python_classes, python_functions): ``(classes, functions)``, each prefixes or glob patterns.
PYTEST_NAMING = (("Test",), ("test",))
_FUNCTIONS = (ast.FunctionDef, ast.AsyncFunctionDef)


def pytest_name(name: str, patterns) -> bool:
    """Whether pytest takes ``name`` for a test by ``patterns`` (python_classes or python_functions),
    as pytest itself matches them: the name starts with one, or matches one that is a glob pattern."""
    return any(name.startswith(pattern) or any(mark in pattern for mark in "*?[") and fnmatch.fnmatch(name, pattern)
               for pattern in patterns)


def _last(node) -> str:
    """The last name of a decorator or a base (``fixture`` of ``pytest.fixture(scope="module")``)."""
    node = node.func if isinstance(node, ast.Call) else node
    return node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else ""


def pytest_unittest(node) -> bool:
    """Whether a class is a unittest case by a base's name (one that ends in ``TestCase``): pytest
    collects it whatever it is called, and its tests are the methods whose names start with
    ``test``, whatever its configuration says of other tests."""
    return any(_last(base).endswith("TestCase") for base in node.bases)


def pytest_class(node, naming=None) -> bool:
    """Whether pytest collects a class: by its name (the classes of ``naming``: pytest_naming, pytest's
    own where None), or as a unittest case (pytest_unittest)."""
    return isinstance(node, ast.ClassDef) and (pytest_name(node.name, (naming or PYTEST_NAMING)[0])
                                               or pytest_unittest(node))


def pytest_function(node, naming=None, unittest=False) -> bool:
    """Whether a statement is a test function as pytest collects one, at a module's top or in a class
    it collects: a function whose name the functions of ``naming`` take (a unittest case's:
    ``unittest``, one whose name starts with ``test``) and that is no fixture."""
    return (isinstance(node, _FUNCTIONS) and pytest_name(node.name, ("test",) if unittest else (naming or PYTEST_NAMING)[1])
            and not any(_last(decorator) in {"fixture", "yield_fixture"} for decorator in node.decorator_list))


def _class_bound(body) -> set:
    """The names the statements of a class body bind there, those under its if, try, with and loop
    blocks included: a name a class nearer in a lineage binds is that class's (pytest_tests)."""
    found, pending = set(), list(body)
    while pending:
        node = pending.pop()
        if isinstance(node, (*_FUNCTIONS, ast.ClassDef)):
            found.add(node.name)
            continue
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            found.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
        elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.For, ast.AsyncFor, ast.With, ast.AsyncWith)):
            found.update(item.id for item in ast.walk(node) if isinstance(item, ast.Name) and isinstance(item.ctx, ast.Store))
        for field in ("body", "orelse", "finalbody"):
            pending.extend(getattr(node, field, None) or [])
        for handler in getattr(node, "handlers", None) or []:
            pending.extend(handler.body)
    return found


def class_lineage(index, lineages, bases) -> list:
    """The classes of a file that the class at ``index`` is made of, the class first, in the order
    Python looks a name up in them (C3, as its __mro__): ``bases`` are its bases among the file's
    classes, ``lineages`` theirs; each class is named by its place in the file. A class of another
    module is not among them. Where no order holds (Python would refuse the class), the bases as
    they stand."""
    found, pending = [index], [list(lineage) for lineage in lineages if lineage] + ([list(bases)] if bases else [])
    while pending:
        head = next((sequence[0] for sequence in pending
                     if not any(sequence[0] in other[1:] for other in pending)), None)
        if head is None:
            return [index, *dict.fromkeys(base for lineage in lineages for base in lineage)]
        found.append(head)
        pending = [rest for rest in (sequence[1:] if sequence[0] == head else sequence for sequence in pending) if rest]
    return found


def pytest_tests(tree, naming=None) -> list:
    """The test functions pytest collects from a parsed module, in the order it collects them:
    ``[(id, function, class)]``, ``id`` as a node id ends (``test_x``, ``TestA::test_x``) and
    ``class`` the class pytest collects a method from (None for a function of the module's top).
    ``naming`` is how the project's configuration names tests (pytest_naming; pytest's own where
    None). A class pytest collects holds its own tests and those it inherits from the classes of
    the file it is made of (class_lineage), as pytest collects them: those of the class furthest up
    first, in the order each class defines them, under the collecting class's own name; a test that
    a class nearer in the lineage binds again (another test, a method, an attribute) is that class's.
    A class of another module is not read. Every reader that lists a file's tests takes them from
    here: the conversion (recovered_tests.Module, original_checks.functions) and holds_tests."""
    found, lineages = [], class_lineages(tree)
    for index, node in enumerate(tree.body):
        if pytest_function(node, naming):
            found.append((node.name, node, None))
        elif isinstance(node, ast.ClassDef):
            if pytest_class(node, naming):
                unittest = pytest_unittest(node)
                bound, inherited = set(), []
                for place in lineages[index]:
                    body = tree.body[place].body
                    if place != index:
                        inherited.append([(node.name + "::" + item.name, item, node) for item in body
                                          if pytest_function(item, naming, unittest) and item.name not in bound])
                    bound |= _class_bound(body)
                found += [test for tests in reversed(inherited) for test in tests]
                found += [(node.name + "::" + item.name, item, node) for item in node.body
                          if pytest_function(item, naming, unittest)]
    return found


def class_lineages(tree) -> dict:
    """{place: lineage} for each class at the top of the parsed module ``tree``, by its place in the
    module's body: the classes of the file it is made of, itself first (class_lineage). A base is
    one of the file's classes where it is a plain name of a class the module has bound above it."""
    classes, lineages = {}, {}  # the classes bound so far, by name; each one's lineage, by place
    for index, node in enumerate(tree.body):
        if isinstance(node, ast.ClassDef):
            bases = [classes[base.id] for base in node.bases if isinstance(base, ast.Name) and base.id in classes]
            lineages[index] = class_lineage(index, [lineages[base] for base in bases], bases)
            classes[node.name] = index
    return lineages


def holds_tests(data: bytes, naming=None) -> bool:
    """Whether Python source defines a test case as pytest collects one from a file it is told to
    collect (pytest_tests): a function at its top level whose name ``naming`` takes for a test's
    (pytest_naming: the project's python_functions; pytest's own, ``test``, where None) and that
    is no fixture, or such a method of a class pytest collects (by its name, python_classes:
    ``Test``; or as a unittest case, a base's name ending in ``TestCase``), its own or one it
    inherits from a class of the file."""
    try:
        tree = ast.parse(data)
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        return False
    return bool(pytest_tests(tree, naming))


def _words(value) -> list:
    return (value.split() if isinstance(value, str) else
            [item for item in value if isinstance(item, str)] if isinstance(value, list) else [])


def pytest_settings(root) -> dict | None:
    """The settings of the project's own pytest configuration: the table of the first configuration
    file at ``root`` that pytest itself would read (_PYTEST_CONFIGURATION; its ``python_files``,
    ``testpaths``, ``addopts`` and the rest, as written: text or lists by name), or None where the
    project has none."""
    root = Path(root)
    settings = None
    for name, section in _PYTEST_CONFIGURATION:
        path = root / name
        try:
            if path.is_symlink() or not path.is_file():
                continue
            text = path.read_text(encoding="utf-8", errors="replace")
            if section is None:
                document = tomllib.loads(text)
                table = (document.get("tool") or {}).get("pytest") if name == "pyproject.toml" else document.get("pytest", document)
                table = table.get("ini_options", table) if isinstance(table, dict) else None
                settings = table if isinstance(table, dict) else None
            else:
                parser = configparser.ConfigParser(interpolation=None, strict=False)
                parser.read_string(text)
                # A pytest.ini is pytest's configuration even without the section, an empty one: pytest
                # reads no further file (a setup.cfg beside it may hold settings it never reads).
                settings = (dict(parser[section]) if parser.has_section(section)
                            else {} if name == "pytest.ini" else None)
        except (OSError, tomllib.TOMLDecodeError, configparser.Error, AttributeError):
            continue
        if settings is not None:
            break
    return settings


def pytest_collection(root) -> tuple[list[str], set[str]]:
    """``(patterns, files)``: what the project's own pytest configuration collects as test files
    beside pytest's own patterns, read from the first configuration file at ``root`` that pytest
    itself would read (pytest_settings). ``patterns`` are its ``python_files`` (a pattern that
    takes every Python file names no test module and is left out), ``files`` the Python files it
    lists among its ``testpaths``, which pytest collects whatever they are called. A notebook
    counts where the configuration names one (``python_files = tests_*.py tests_*.ipynb``): a
    plugin runs it. Which functions and classes of such a file are tests: pytest_naming."""
    settings = pytest_settings(root)
    if settings is None:
        return [], set()
    patterns = [pattern for pattern in _words(settings.get("python_files"))
                if not fnmatch.fnmatch("no_such_module_as_this.py", pattern)]
    files = {PurePosixPath(item).as_posix() for item in _words(settings.get("testpaths"))
             if item.endswith(COLLECTED_SUFFIXES)}
    return patterns, files


def pytest_naming(root) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """``(classes, functions)``: how the project's own pytest configuration (pytest_settings) names
    its test classes and its test functions and methods, its ``python_classes`` and
    ``python_functions``, each a tuple of prefixes and glob patterns (pytest_name); pytest's own
    (PYTEST_NAMING) for each it does not set. Every reader that decides which functions of a test
    file are tests takes it (pytest_tests)."""
    settings = pytest_settings(root) or {}
    return tuple(tuple(_words(settings[key])) if key in settings else default
                 for key, default in zip(("python_classes", "python_functions"), PYTEST_NAMING))


COLLECTED_SUFFIXES = (".py", ".ipynb")  # what a pytest configuration can name as a test file: a module, a notebook


def collected_as_test(relative: str, data: bytes, collection, naming=None) -> bool:
    """Whether the project's own pytest configuration (``collection``: pytest_collection) collects the
    file ``relative`` as a test: a Python file that defines a test case as the configuration names
    one (holds_tests, ``naming``: pytest_naming), or a notebook, which a plugin runs as a whole
    (tqdm's ``tests_notebook.ipynb`` under nbval). Such a file is a test whatever it is called.
    Nothing else that a file holds makes it one: a module of the product may import a test runner
    and define names that start with test."""
    return collected_name(relative, collection) and (relative.endswith(".ipynb") or holds_tests(data, naming))


def collected_name(relative: str, collection) -> bool:
    """Whether the name of the Python file or notebook ``relative`` is one the project's own pytest
    configuration collects (``collection``: pytest_collection): what it holds is not looked at."""
    patterns, files = collection
    path = PurePosixPath(relative)
    if path.suffix == ".ipynb":
        # A notebook only where the configuration names notebooks: a pattern that ends in .ipynb and does not
        # take every one of them. A pattern without a suffix (check_*) is written for modules. Never an
        # editor's saved copy.
        patterns = [pattern for pattern in patterns if pattern.endswith(".ipynb")
                    and not fnmatch.fnmatch("no_such_notebook_as_this.ipynb", pattern)]
        if ".ipynb_checkpoints" in path.parts:
            return False
    return path.suffix in COLLECTED_SUFFIXES and (relative in files or any(
        fnmatch.fnmatch(relative if "/" in pattern else path.name, pattern) for pattern in patterns))


def test_by_prefix_alone(path: str) -> bool:
    """Whether ``path`` is a test by nothing but a name that starts with ``test_``, below a
    directory that is none of tests (pkg/test_time_augmentation.py). Such a file is production
    source unless it imports a test runner (capabilities._test_file), which only a file that
    parses can show."""
    p = PurePosixPath(path)
    return len(p.parts) > 1 and p.name.startswith("test_") and classify(str(p.parent / p.name[5:])) != "test"


# The directories of coding agents, in any directory of a repository (lower case): what lies in one is an
# agent's instructions, settings and skills, which other tools run or obey (rewrite.acted_on). No
# capability owns such a file and no candidate holds one of an author's, so a script there is no
# production source, whatever its suffix.
AGENT_DIRECTORIES = frozenset({".claude", ".codex", ".cursor", ".gemini", ".windsurf", ".roo", ".cline", ".clinerules",
                               ".continue", ".aider", ".agents", ".opencode", ".kiro", ".amazonq", ".junie", ".qwen"})


def may_be_production(path: str) -> bool:
    """Whether the file at ``path`` may be production source, by its name alone: one with a source
    suffix that is no test by its path, or a test by nothing but its ``test_`` name
    (test_by_prefix_alone), and that lies in no agent tool's directory (AGENT_DIRECTORIES). The
    production inventory (capabilities._source_inventory) holds no file this says False of; it is
    asked where a file cannot be looked at, or need not be.

    So a link from one agent tool's directory to another's (.claude/skills -> ../.agents/skills)
    leads to no production source, where its files lie or by the path the link gives them, and is
    kept as a link (collect_snapshot); a link that gives a script of a skill a path outside every
    such directory is not."""
    parts = PurePosixPath(path).parts
    return (PurePosixPath(path).suffix.lower() in SOURCE_SUFFIXES and not recovered_test(path)
            and AGENT_DIRECTORIES.isdisjoint(part.lower() for part in parts[:-1])
            and (classify(path) != "test" or test_by_prefix_alone(path)))


def blocking(snapshot: dict, uses=None) -> list:
    """The findings that ``snapshot`` is incomplete for, as it recorded them (collect_snapshot).

    ``uses`` is given by a reader that knows which files its run uses (a plan's selection:
    capabilities.selection_uses): a finding about one file that stops only such a reader
    (SELECTABLE) is then left out where ``uses(finding)`` is false. Every other blocking finding
    stays, for every reader. Without ``uses`` this is what makes the snapshot's ``complete`` false.

    A snapshot that was written before findings were recorded (a baseline of an earlier version)
    has nothing to decide by file: where it is incomplete, it is so for every reader, by one finding
    for each of its warnings."""
    found = snapshot.get("findings")
    if found is None or not snapshot.get("complete") and not any(finding.get("blocking") for finding in found):
        # No findings to decide by, or a record that says incomplete and names no finding for it.
        if snapshot.get("complete"):
            return []
        return [{"code": "unrecorded", "path": None, "kind": None, "blocking": True, "message": message}
                for message in snapshot.get("warnings") or ["The snapshot did not inspect every file."]]
    return [finding for finding in found if finding.get("blocking")
            and (uses is None or finding.get("code") not in SELECTABLE or uses(finding))]


# What a snapshot only notes, by the code of the finding: how one file and how several are said.
NOTED = {
    "unparsable": ("Python file that is no production source does not parse",
                   "Python files that are no production source do not parse"),
    "linked_directory": ("link to a directory without production source is kept as a link",
                         "links to directories without production source are kept as links"),
    "submodule": ("Git submodule is not fetched: it is kept at its commit and none of its files is read",
                  "Git submodules are not fetched: each is kept at its commit and none of their files is read"),
    "submodule_left_out": ("Git submodule below a directory that is never inspected is not the empty directory of "
                           "one that is not fetched, and is left out with its directory",
                           "Git submodules below directories that are never inspected are not the empty directories "
                           "of ones that are not fetched, and are left out with their directories"),
    "setup_not_placed": ("test configuration names setup files for a project whose root it does not write as a "
                         "plain string: they are not held as tests",
                         "test configurations name setup files for projects whose roots they do not write as "
                         "plain strings: they are not held as tests"),
}
# How a note says what lies where the commit holds a submodule below a directory that is never inspected.
_LEFT_OUT = {"populated": "it is checked out here", "missing": "its directory is missing",
             "replaced": "a file or a link lies in its place", "unreadable": "its directory cannot be listed"}


# What Git says, and only then, where a directory is in no repository (asked with plain_words): the first
# where it looked for one up to the top, the second where it stopped at the mount point of the file system the
# directory lies on (Git looks no further up unless it is told to, and the mount point's path follows).
_NO_REPOSITORY = (b"not a git repository (or any of the parent directories)",
                  b"not a git repository (or any parent up to mount point ")


class GitUnanswered(RuntimeError):
    """Git did not say what a job's step has to know before it acts (submodule_entries)."""


def submodule_entries(tree, commit=None, *, timeout: float = 60, strict: bool = False) -> dict:
    """The Git submodules of the tree at ``tree``, each with the commit it is pinned at: those of
    its index, or with ``commit`` those of that commit. Empty for a tree that holds none, and for
    a plain directory, which is in no repository.

    Where Git gives no answer (it does not end in time, cannot be started, or fails, whatever
    for) nothing is known, which is another thing than "none". ``strict`` is for a reader that
    acts on the answer (a job's steps: what they keep, empty, compare and deliver): it gets a
    GitUnanswered, a RuntimeError, with the reason. Without it the answer is empty, for a reader
    that only chooses its words by it. A plain directory is one of which Git itself says that no
    repository is there or above it, as far up as it looks: to the top, or to the mount point of
    the file system the directory lies on (_NO_REPOSITORY, either phrase). No other failure of Git
    is read as that."""
    args = ("ls-files", "-z", "--stage") if commit is None else ("ls-tree", "-r", "-z", "--full-tree", commit)
    try:
        listed = run_git(Path(tree), *args, timeout=timeout, plain_words=True)
    except (subprocess.TimeoutExpired, OSError) as error:
        if strict:
            raise GitUnanswered("Git did not say which submodules %s holds (%s), so nothing is known of them"
                                % ("the commit " + commit[:12] if commit else "the tree",
                                   "it did not answer within %d seconds" % timeout
                                   if isinstance(error, subprocess.TimeoutExpired) else type(error).__name__)) from None
        return {}
    if listed.returncode:
        if any(words in (listed.stderr or b"") for words in _NO_REPOSITORY):
            return {}  # Git itself says that no repository is here or above: a plain directory holds no entry
        # Also where Git fails for something else than this question (a configuration it cannot read, a
        # repository of another owner): that it answers no command is not "this tree has no submodule".
        if strict:
            raise GitUnanswered("Git did not say which submodules %s holds (git %s failed), so nothing is known "
                                "of them" % ("the commit " + commit[:12] if commit else "the tree", args[0]))
        return {}
    found = {}
    for record in filter(None, listed.stdout.split(b"\0")):
        meta, _, name = record.partition(b"\t")
        fields = meta.split()
        if fields and fields[0] == b"160000":  # index: mode, commit, stage; tree: mode, type, commit
            found[os.fsdecode(name)] = fields[1 if commit is None else 2].decode("ascii")
    return found


def empty_submodules(tree) -> list:
    """Make the directory of every Git submodule of the index of the tree at ``tree`` the empty
    directory a worktree has for it, and return the paths where something had to go. Git lists
    nothing that lies in such a directory (not as untracked, not as changed), so what a stopped
    step left there no reset removes, and a tree that holds it can be bound by no one.

    A directory that may not be listed or written (a step left it so) is opened first: what a
    job's steps leave in the job's own tree is this account's. Where a directory still cannot be
    emptied, or Git does not say which submodules the tree has, a RuntimeError says which and why:
    the tree is then not one a job goes on from."""
    cleared = []
    for name in sorted(submodule_entries(tree, strict=True)):
        path = Path(tree) / name
        state = submodule_state(path)
        if state == "empty":
            continue
        cleared.append(name)
        try:
            if state == "replaced":
                path.unlink()
            elif state in {"populated", "unreadable"}:
                _remove_directory(path)
            path.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            raise RuntimeError("The directory of the Git submodule %s could not be made the empty directory a "
                               "worktree has for it (%s: %s)" % (name, type(error).__name__, error.strerror or error)
                               ) from None
    return cleared


def _remove_directory(path) -> None:
    """Remove the directory at ``path`` with all it holds, also where a directory in it may not be
    listed or written: each is given this account's full access first. No link is followed."""
    os.chmod(path, 0o700)
    with os.scandir(path) as entries:
        held = list(entries)
    for entry in held:
        if entry.is_dir(follow_symlinks=False):
            _remove_directory(entry.path)
        else:
            os.unlink(entry.path)
    os.rmdir(path)


def submodule_state(path) -> str:
    """What a checkout holds at ``path``, where its commit holds a Git submodule: ``empty`` (the
    directory a worktree has for a submodule that was not fetched), ``populated`` (fetched: the files
    there are another repository's), ``missing``, ``replaced`` (a file or a link lies there) or
    ``unreadable`` (a directory this account may not list)."""
    if os.path.islink(path):
        return "replaced"
    try:
        with os.scandir(path) as entries:
            return "populated" if next(entries, None) is not None else "empty"
    except FileNotFoundError:
        return "missing"
    except NotADirectoryError:
        return "replaced"
    except OSError:
        return "unreadable"


def note_lines(snapshot: dict, shown: int = 10) -> list:
    """What ``snapshot`` noted and did not stop for, as lines for a reader (a review's receipt, a
    report's limitations): one line for each kind of note, with how many files it is about and
    the first ``shown`` of them by name. No line for a snapshot without notes, or for one of an
    earlier version, which recorded none."""
    paths = {}
    for finding in snapshot.get("findings") or []:
        if not finding.get("blocking") and finding.get("code") in NOTED and isinstance(finding.get("path"), str):
            paths.setdefault(finding["code"], []).append(finding["path"])
    return ["Noted when the original was read, and no reason against it: %d %s (%s%s)." % (
                len(names), NOTED[code][len(names) > 1], ", ".join(names[:shown]),
                "" if len(names) <= shown else " and %d more" % (len(names) - shown))
            for code, names in sorted(paths.items())]


def is_source(name: str, entry: dict | None = None) -> bool:
    """Whether the file ``name`` is source by its suffix: one of SOURCE_SUFFIXES, or a TypeScript
    module (MODULE_SUFFIXES) that the snapshot holding it took for source (``entry``: its entry
    there, whose kind says so). A reader of a snapshot asks this and not the suffix list."""
    suffix = PurePosixPath(name).suffix.lower()
    return suffix in SOURCE_SUFFIXES or suffix in MODULE_SUFFIXES and isinstance(entry, dict) and entry.get("kind") == "source"


def node_packages(names) -> set:
    """The directories at which a tree with the files ``names`` declares a Node package: where its
    manifest lies (a package.json), outside the directories that are never inspected. The root is ''."""
    from . import ecosystems
    return {os.path.dirname(name) for name in names if PurePosixPath(name).suffix.lower() == ".json"
            and "node" in ecosystems.declared([name])
            and not any(is_skipped_dir(part) for part in PurePosixPath(name).parts)}


def is_text(head) -> bool:
    """Whether a file is text, by its beginning (``head``: its first SNIFFED_BYTES bytes, or the
    text they were read as): it holds no NUL there, which a recording or an image does."""
    return (b"\0" if isinstance(head, bytes) else "\0") not in head[:SNIFFED_BYTES]


def module_file(root, name: str, packages=None) -> bool:
    """The rule for a file with a module's suffix (MODULE_SUFFIXES): whether the file ``name`` of the
    tree at ``root`` is a TypeScript module. It is one where the tree declares a Node package at or
    above its directory (``packages``: node_packages of the tree's files; asked of the directories
    themselves when None) and the file is text (is_text). There is one such rule: a snapshot asks
    it and holds the answer as the file's kind (is_source, node_source), and a reader that has
    names alone asks it of the tree it reads."""
    from . import ecosystems
    root, parents = Path(root), [""] + [parent.as_posix() for parent in PurePosixPath(name).parents
                                        if parent.as_posix() != "."]
    if packages is None:
        def declares(directory):
            try:
                return "node" in ecosystems.declared_at(root / directory)
            except OSError:
                return False
        below = any(not any(is_skipped_dir(part) for part in PurePosixPath(directory).parts) and declares(directory)
                    for directory in parents)
    else:
        below = _below(name, packages)
    if not below:
        return False
    path = root / name
    try:
        if path.is_symlink() or not path.is_file():
            return False
        with path.open("rb") as stream:
            return is_text(stream.read(SNIFFED_BYTES))
    except OSError:
        return False


def node_source(name: str, entry: dict | None = None) -> bool:
    """Whether the file ``name`` is source of the node ecosystem: the one answer to that question
    for whoever reads a snapshot's files. It is one by the table's suffixes (ecosystems.is_source:
    a declaration file is none), and with a module's suffix (MODULE_SUFFIXES) only where the
    snapshot that holds it took it for source (``entry``: its entry there), which is where the
    tree declares a Node package at or above it and the file is text (module_file). Without an
    entry a module's suffix says nothing: ``.mts`` is a camera's recording too."""
    from . import ecosystems
    return ecosystems.is_source(name, "node") and (
        PurePosixPath(name).suffix.lower() not in MODULE_SUFFIXES or is_source(name, entry))


def unlisted(snapshot: dict) -> bool:
    """Whether ``snapshot`` lists no file because Git did not answer in time (the finding
    ``unlisted``): nothing is known of the tree then, which is another thing than a tree that holds
    no file. A reader that concludes something from a file's absence asks this first."""
    return any(finding.get("code") == "unlisted" for finding in snapshot.get("findings") or ())


def without_fingerprint(snapshot: dict) -> list:
    """The findings of ``snapshot`` that stop only a reader using their file (SELECTABLE) and of
    which it recorded no fingerprint: in a snapshot of this version, a link that leads nowhere
    whose text is absolute, leads out of the repository or passes another link
    (dangling_link_fingerprint). No candidate's finding is ever taken for such a one
    (capabilities.candidate_use), so every candidate that holds the link is incomplete for it,
    whatever is selected. A candidate that does not hold the link is not: a job's candidates hold
    the selection's and the verifier's files alone (rewrite.integrate), so a link their selection
    does not use is in none of them, except one at a name the verifier keeps in every candidate
    (a dedicated pytest file, an ignore file: doctor.task_doctor blocks for it); by hand, removing
    the link from the candidate's commit clears it."""
    return [finding for finding in blocking(snapshot)
            if finding.get("code") in SELECTABLE and not isinstance(finding.get("sha256"), str)]


def stops_every_reader(snapshot: dict) -> list:
    """The findings of ``snapshot`` that stop every reader, whatever its run uses: ``blocking``
    without the findings about one file that stop only a reader using that file (SELECTABLE). What
    is left says that the tree was not listed or not read as it is: a binding of its files and a
    count of their size are not whole, and no selection changes that."""
    return blocking(snapshot, lambda finding: False)


def collect_snapshot(
    root: str | Path, scope: str = ".", *, exclude_paths: set[str] | None = None,
    analyze: bool = True,
) -> dict:
    """Fingerprint bounded repository files, optionally omitting Python parsing.

    ``analyze=False`` retains enumeration, safety checks, hashes and file metrics.
    Analysis/contracts and function/branch metrics are empty/zero in that mode;
    it cannot assert Python parse completeness or replace an analyzed snapshot.

    A link to a file of the repository is a file of the snapshot, bound to its link text. A link to
    a directory is one in two cases, each one entry whose link text is what is frozen, while the
    files it leads to are hashed where they are. From tests to tests: a link in a directory of tests
    that leads straight to another directory of tests of the repository, which the snapshot holds
    whole (tests/certs/valid/ca -> ../expired/ca). And to a directory without production source: a
    link Git lists, itself neither source, a test nor a dependency file by its name, that leads
    straight to a directory of the repository which the snapshot holds whole and in which no file
    may be production source, where it lies or by the path the link gives it
    (docs/assets/readme_assets -> ../../assets); its entry says ``directory`` and is noted. Any other directory link is left out with a warning, and the
    snapshot is incomplete: one into production (also a production directory called
    test_support), one that passes another link, one to a directory Git ignores.

    What the snapshot could not take as it is, it records three ways. ``findings`` holds every
    one as data: its ``code``, the ``path`` of the file (None for a finding about the tree), the
    file's ``kind`` (by its path alone where the file was not read), whether it is ``blocking``,
    and its ``message``. ``warnings`` holds the words of the blocking ones and ``notes`` the words
    of the others, each list up to MAX_MESSAGES (``notes_total`` counts every note). ``complete``
    says that nothing is blocking. A Python file that does not parse blocks only where it may be
    production source (its kind is ``source``, or it is a test by its ``test_`` name alone:
    test_by_prefix_alone); a test's data file, an example or a template written for another
    Python is noted. A reader that knows which files its run uses asks ``blocking`` instead of
    ``complete``. A finding that stops only such a reader (SELECTABLE) also says ``sha256``, what
    was read of its file: the fingerprint of a Python file that does not parse, as its entry has
    it, and of the text of a link that leads nowhere, where that text stays inside the repository
    (dangling_link_fingerprint); None where no fingerprint is taken of the link (an absolute
    text, one that leads out or passes another link). By it a candidate's finding is told from
    the original's own (capabilities.candidate_use). A snapshot written before findings said it
    has no such key, which is how a reader tells it from one that looked and took none.

    Source, test and dependency files are read whole, up to MAX_TOTAL_BYTES in all and MAX_FILES in
    number; every other file is hashed as it is read and counts against neither, only against
    MAX_ENTRIES with every file.

    A Git submodule is an entry of the commit and no file. One that was not fetched (the empty
    directory a worktree has for it) is noted and listed in ``submodules`` with the commit it is
    pinned at, wherever it lies; nothing of it is read. One that is checked out is a blocking
    finding outside the directories that are never inspected: its files are another repository's.
    So is one whose directory is missing, replaced by a file or a link, or cannot be listed. Below
    a directory that is never inspected such a submodule is left out with the directory and noted.
    A Git that does not answer in time is a blocking finding too, with its reason and no file
    listed: where it does not say whether the directory is a repository, or does not list the
    working tree within LIST_SECONDS.

    A file's ``kind`` is read from its path (classify), with one addition that holds with and
    without the analysis: a Python file that is source by its name is a ``test`` when the project's
    own pytest configuration collects it and it defines a test case as that configuration names
    one (collected_as_test, pytest_naming), so it is
    frozen with the tests, not rewritten, and no part of the measured size. That is read from the
    file and the configuration at the root alone, so a file has the same kind in the original and
    in a candidate that holds it unchanged.
    """
    root = Path(root).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise ValueError("Repository path must be a directory")
    if Path(scope).is_absolute():
        raise ValueError("Scope must be relative to the repository")
    selected = root / scope
    if not selected.exists() or not selected.resolve().is_relative_to(root):
        raise ValueError("Scope must exist inside the repository")
    scope_path = selected.resolve().relative_to(root).as_posix()
    selected_is_dir = selected.is_dir()
    unasked = None  # Git's own words where it did not say in time whether a repository is here
    try:
        head = _git(root, "rev-parse", "HEAD")
        common = _git(root, "rev-parse", "--git-common-dir")
    except GitTimeout as late:
        head, common, unasked = None, None, str(late)
    repository_id = str((root / common).resolve()) if common else str(root)
    excluded = set(exclude_paths or ())
    warnings, files, analysis, rust_analysis, contracts = [], {}, {}, {}, {}
    findings, notes = [], []
    complete = True

    def found(code, message, rel=None, kind=None, stops=True, **held):
        """Record one finding: among the warnings where it ``stops`` the snapshot from being
        complete, else among the notes. ``held``: what else the finding says, as given: ``sha256``,
        what was read of its one file, where a later reader holds a candidate's finding to it (None:
        looked at, and no fingerprint is taken of it)."""
        nonlocal complete
        findings.append({"code": code, "path": rel, "kind": kind, "blocking": stops, "message": message, **held})
        if stops:
            complete = False
        said = warnings if stops else notes
        if len(said) < MAX_MESSAGES:
            said.append(message)

    def plain_directory_link(rel, resolved, listed):
        """Whether the link ``rel`` to the directory ``resolved`` is one to a directory without
        production source that this snapshot holds whole: a link that is neither source, a test
        nor a dependency file by its own name, that leads straight there (where its own text
        points, with no other link on the way, since only this link is frozen), to a directory in
        scope, with no file excluded, under no skipped directory, that does not hold the link
        itself, and of whose ``listed`` files at least one lies there and none may be production
        source (may_be_production), where it lies or by the path the link gives it. A directory
        Git ignores has no listed file, a link into production would give the same source a
        second path, and a link from a package to a directory of test modules would make those
        production source by their second path."""
        if not resolved.is_dir() or classify(rel) != "other":
            return False
        target = resolved.relative_to(root).as_posix()
        straight = os.path.normpath(os.path.join(os.path.dirname(rel), os.readlink(root / rel)))
        below = target + "/"
        inside = [name for name in listed if name.startswith(below)]
        return (straight == target and in_scope(target) and target not in excluded
                and not any(name.startswith(below) for name in excluded)
                and not (rel + "/").startswith(below)
                and not any(is_skipped_dir(part) for part in PurePosixPath(target).parts)
                and bool(inside) and not any(may_be_production(name) or may_be_production(rel + "/" + name[len(below):])
                                             for name in inside))

    def in_scope(rel):
        return (
            scope_path == "."
            or rel == scope_path
            or selected_is_dir
            and rel.startswith(scope_path + "/")
        )

    def test_directory_link(rel, resolved, listed=None):
        """Whether the link ``rel`` to the directory ``resolved`` leads from a directory of tests
        straight to a directory of tests that this snapshot holds whole, and not to one that holds the
        link itself. Straight: where the link's own text points, with no other link on the way, since
        only this link is frozen. A directory of tests: by a part of its path (in_test_directory), not
        by a name that starts like a test. Held whole: in scope, with no file excluded and, where the
        files are ``listed`` already, at least one of them among those (a directory Git ignores has
        none, and the link would lead to what no snapshot covers)."""
        if not resolved.is_dir() or not resolved.is_relative_to(root):
            return False
        target = resolved.relative_to(root).as_posix()
        straight = os.path.normpath(os.path.join(os.path.dirname(rel), os.readlink(root / rel)))
        below = target + "/"
        return (straight == target and in_test_directory(os.path.dirname(rel)) and in_test_directory(target)
                and in_scope(target) and target not in excluded and not any(name.startswith(below) for name in excluded)
                and not (rel + "/").startswith(below)
                and not any(is_skipped_dir(part) for part in PurePosixPath(target).parts)
                and (listed is None or any(name.startswith(below) for name in listed)))

    gitlinks, submodules, tracked = {}, {}, set()
    if unasked is not None:
        # Not walked as a plain folder either: whether Git holds these files is what was asked.
        found("unlisted", unasked + ", so it is not known whether this directory is a Git repository and no file "
              "of it was listed (a slow file system); try again when it answers faster")
        candidates = []
    elif common:
        git_warnings = []
        try:
            raw = _git(root, "ls-files", "-z", "--cached", "--others", "--exclude-standard",
                       warnings=git_warnings, timeout=LIST_SECONDS)
            # The entries Git holds as submodules (mode 160000), each with the commit it is pinned at.
            staged = _git(root, "ls-files", "-z", "--stage", timeout=LIST_SECONDS) if raw is not None else None
        except GitTimeout as late:
            # A reason, not an error: a tree too large for this file system to list in the time given.
            found("unlisted", str(late) + ", so no file of the working tree was listed (a large tree on a slow "
                  "file system); narrow --scope, or try again when the file system answers faster")
            raw, staged = "", ""
        for message in git_warnings:
            found("git_warning", message)
        if raw is None or staged is None:
            raise ValueError("Cannot enumerate Git working tree")
        candidates = sorted(set(raw.split("\0")) - {""})
        for record in filter(None, staged.split("\0")):
            meta, _, name = record.partition("\t")
            tracked.add(name)
            if meta.startswith("160000 "):
                gitlinks[name] = meta.split()[1]
    else:
        candidates = []
        walk_root = selected if selected_is_dir else selected.parent

        def walk_error(error):
            found("unlisted_directory", "Cannot enumerate directory: " + str(error.filename) + ": " + type(error).__name__)

        entries = (
            os.walk(walk_root, followlinks=False, onerror=walk_error)
            if selected_is_dir
            else [(str(selected.parent), [], [selected.name])]
        )
        for directory, dirs, names in entries:
            for name in dirs:
                entry = Path(directory, name)
                if not is_skipped_dir(name) and entry.is_symlink():
                    rel = entry.relative_to(root).as_posix()
                    try:
                        linked = test_directory_link(rel, entry.resolve(strict=True))
                    except (OSError, RuntimeError):
                        linked = False
                    if linked and in_scope(rel) and rel not in excluded:
                        candidates.append(rel)  # one entry, like a file: its link text
                    else:
                        found("directory_link", "Skipped symbolic link directory: " + rel, rel, classify(rel))
            dirs[:] = sorted(
                d for d in dirs if not is_skipped_dir(d) and not Path(directory, d).is_symlink()
            )
            for name in sorted(names):
                rel = Path(directory, name).relative_to(root).as_posix()
                if in_scope(rel) and rel not in excluded:
                    candidates.append(rel)
                if len(candidates) > MAX_ENTRIES:
                    found("file_limit", "File limit reached (%d files in all); narrow --scope to complete "
                          "inspection" % MAX_ENTRIES)
                    break
            if len(candidates) > MAX_ENTRIES:
                break
    total_bytes, unmeasured, unread, uncounted = 0, set(), {}, set()
    looked = 0  # the files of this snapshot that are source, tests or dependency files (MAX_FILES)
    # The directories at which the tree declares a Node package: a TypeScript module at or below one is
    # source where it is text (MODULE_SUFFIXES).
    packages = node_packages(candidates)
    # The files the test configuration at the root of a Node package runs before the tests: tests, as the
    # setup files are that are named as such.
    misplaced = []
    configured = configured_setup_files(root, set(candidates), misplaced) if "" in packages else set()
    for rel in misplaced:
        # Said, so that a receipt does not pass over setup files that stay an author's to rewrite.
        found("setup_not_placed", "The test configuration names setup files for a project whose root it does not "
              "write as a plain string, so they are not held as tests: " + rel, rel, classify(rel), stops=False)
    collection, naming = pytest_collection(root), pytest_naming(root)
    for rel in candidates:
        if rel in excluded or not in_scope(rel):
            continue
        parts = Path(rel).parts
        skipped = next((index for index, part in enumerate(parts) if is_skipped_dir(part)), None)
        if rel in gitlinks:
            # A submodule is one entry of the commit, wherever it lies and whatever its name says it is. One
            # that was not fetched is the empty directory a worktree has for it: none of its files is this
            # repository's, none is read, and the commit it is pinned at is all that is held of it.
            state = submodule_state(root / rel)
            if state == "empty":
                submodules[rel] = gitlinks[rel]
                found("submodule", "Git submodule that is not fetched, kept at its commit " + gitlinks[rel][:12]
                      + " and not read: " + rel, rel, "other", stops=False)
                continue
            if skipped is not None:
                # Below a directory nanolize never inspects it is left out with that directory, as it always
                # was: nothing there is read, and a worktree made from the commit holds it empty. It is said,
                # so that a receipt does not pass over an entry of the commit in silence.
                found("submodule_left_out", "Git submodule below a directory that is never inspected, left out "
                      "with its directory (" + _LEFT_OUT[state] + "): " + rel, rel, "other", stops=False)
            else:
                found(*{"populated": ("submodule_checked_out", "Git submodule that is checked out here, whose files "
                                      "are none of this repository's (a worktree made from the commit holds it "
                                      "empty; `git submodule deinit` empties it here): " + rel),
                        "missing": ("missing", "The directory of a Git submodule is missing: " + rel),
                        "replaced": ("not_regular", "A file or a link lies where the commit holds a Git submodule: "
                                     + rel),
                        "unreadable": ("unreadable", "Cannot list the directory of a Git submodule: " + rel),
                        }[state], rel, "other")
            continue
        if skipped is not None:
            if skipped < len(parts) - 1:
                directory = parts[skipped]
                private = any(is_private_state(part) for part in parts)
                if directory in UNMEASURED_DIRS or (rel in tracked and not private):
                    unmeasured.add("/".join(parts[:skipped + 1]) + "/")
            continue
        path = root / rel
        kind = classify(rel)
        if kind == "other" and path.suffix.lower() in MODULE_SUFFIXES and packages and module_file(root, rel, packages):
            kind = "source"
        if kind == "source" and rel in configured or kind in ("source", "other") and setup_test(rel, packages):
            kind = "test"
        if (kind != "other" and looked >= MAX_FILES) or len(files) >= MAX_ENTRIES:
            found("file_limit", "File limit reached (%d source, test and dependency files, %d files in all); "
                  "narrow --scope to complete inspection" % (MAX_FILES, MAX_ENTRIES))
            break
        try:
            resolved = path.resolve(strict=True)
        except (OSError, RuntimeError) as exc:
            # A link that leads nowhere, or round in a circle, is a finding about that one entry. A
            # file that is listed and gone is a tree that changed, and one that cannot be reached
            # for another reason (a directory this account may not enter) has bytes nobody read.
            nowhere = isinstance(exc, (FileNotFoundError, RuntimeError)) or getattr(exc, "errno", None) == errno.ELOOP
            code = ("broken_link" if nowhere and path.is_symlink()
                    else "missing" if isinstance(exc, FileNotFoundError) else "unreadable")
            found(code, "Cannot resolve " + rel + ": " + type(exc).__name__, rel, kind,
                  **({"sha256": dangling_link_fingerprint(root, rel)} if code == "broken_link" else {}))
            continue
        if not resolved.is_relative_to(root):
            found("external_link", "Skipped external symbolic link: " + rel, rel, kind)
            continue
        link_target = os.readlink(path) if path.is_symlink() else None
        if link_target is not None and test_directory_link(rel, resolved, candidates):
            files[rel] = {"sha256": fingerprint(b"", link_target), "size": 0, "kind": "test",
                          "symlink_target": link_target}
            continue
        if link_target is not None and common and plain_directory_link(rel, resolved, candidates):
            files[rel] = {"sha256": fingerprint(b"", link_target), "size": 0, "kind": "other",
                          "symlink_target": link_target, "directory": True}
            found("linked_directory", "Link to a directory without production source, kept as a link: " + rel,
                  rel, "other", stops=False)
            uncounted.add(rel)
            continue
        if link_target is not None and (
            not resolved.is_file()
            or any(is_skipped_dir(part) for part in resolved.relative_to(root).parts)
        ):
            found("link_target", "Skipped symbolic link into an excluded or non-file target: " + rel, rel, kind)
            continue
        if not path.is_file():
            found("not_regular", "Skipped missing or non-regular file: " + rel, rel, kind)
            continue
        # Read whole only what is looked at: any other file is hashed as it is read (MAX_TOTAL_BYTES).
        counted = kind != "other"
        try:
            size = path.stat().st_size
            if counted and (unread or total_bytes + size > MAX_TOTAL_BYTES):
                unread[rel] = size  # measured, not read, so the warning can give the whole total
                continue
            with path.open("rb") as stream:
                if counted:
                    data = stream.read(size + 1)
                    read, sha256 = len(data), fingerprint(data, link_target)
                else:
                    data, read, sha256 = b"", *_hashed(stream, link_target, size)
        except OSError as exc:
            found("unreadable", "Cannot read " + rel + ": " + type(exc).__name__, rel, kind)
            continue
        if read > size:
            found("changed_while_read", "File grew while being read: " + rel, rel, kind)
            continue
        if counted:
            total_bytes += read
        else:
            uncounted.add(rel)
        # A module, or a notebook (no source by its suffix): a test where the project's pytest collects it.
        # A notebook is one by its name alone, so the bytes of a file that was only hashed are not asked for.
        if kind in {"source", "other"} and collected_as_test(rel, data, collection, naming):
            kind = "test"
        files[rel] = {
            "sha256": sha256,
            "size": read,
            "kind": kind,
        }
        looked += counted
        if link_target is not None:
            files[rel]["symlink_target"] = link_target
        if is_source(rel, files[rel]):
            files[rel]["lines"] = len(data.splitlines())
        if analyze and path.suffix in {".py", ".pyi"}:
            try:
                encoding, _ = tokenize.detect_encoding(io.BytesIO(data).readline)
                facts = analyze_python(data.decode(encoding), rel)
                analysis[rel] = facts
                if kind == "source":
                    contracts[rel] = facts["contracts"]
            except (SyntaxError, UnicodeError, ValueError, RecursionError) as exc:
                # No analysis and no contract of this file. That stops a reader only where the file may
                # be production source; a test's data, an example or a template is said and kept.
                production = kind in {"source", "test"} and may_be_production(rel)
                found("unparsable", "Python analysis unavailable for " + rel + ": " + type(exc).__name__
                      + ("" if production else " (a file that is no production source, so only noted)"),
                      rel, kind, stops=production, **({"sha256": sha256} if production else {}))
        elif analyze and path.suffix == ".rs":
            try:
                rust_analysis[rel] = analyze_rust(data.decode("utf-8"), rel)
            except (UnicodeError, ValueError, RecursionError) as exc:
                production = kind in {"source", "test"} and may_be_production(rel)
                found("unparsable", "Rust analysis unavailable for " + rel + ": " + type(exc).__name__
                      + ("" if production else " (a file that is no production source, so only noted)"),
                      rel, kind, stops=production, **({"sha256": sha256} if production else {}))
    if unread:
        sizes = {**{rel: entry["size"] for rel, entry in files.items() if rel not in uncounted}, **unread}
        largest = sorted(sizes.items(), key=lambda item: (-item[1], item[0]))[:5]
        found("byte_limit",
              f"Total byte limit exceeded: {sum(sizes.values())} bytes of source, test and dependency files in "
              f"scope, limit {MAX_TOTAL_BYTES}; {len(unread)} of {len(sizes)} such files not read; largest: "
              + ", ".join(f"{rel} ({size} bytes)" for rel, size in largest)
              + "; narrow --scope to complete inspection")
    source_facts = ([f for rel, f in analysis.items() if files[rel]["kind"] == "source"]
                    + [f for rel, f in rust_analysis.items() if files[rel]["kind"] == "source"])
    functions = [fn for facts in source_facts for fn in facts["functions"]]
    return {
        "schema_version": 1,
        "root": str(root),
        "repository_id": repository_id,
        "git_head": head,
        "scope": scope_path,
        "files": files,
        "contracts": contracts,
        "analysis": analysis,
        "rust_analysis": rust_analysis,
        "metrics": {
            "source_files": sum(f["kind"] == "source" for f in files.values()),
            "source_lines": sum(f.get("lines", 0) for f in files.values() if f["kind"] == "source"),
            "function_count": len(functions),
            "branch_count": sum(f["branches"] for f in functions),
        },
        "warnings": warnings,
        "complete": complete,
        "findings": findings,
        "notes": notes,
        "notes_total": sum(not finding["blocking"] for finding in findings),
        # Left out, so a limitation (analysis.coverage_limitations), not an inventory warning. At most 20:
        # directories of other skipped names, listed for their tracked files, before those of UNMEASURED_DIRS.
        "unmeasured": sorted(sorted(unmeasured, key=lambda name: (PurePosixPath(name).name in UNMEASURED_DIRS, name))[:20]),
        # The submodules that were not fetched, each with the commit it is pinned at: entries of the commit
        # that are no files of the snapshot (the key is absent where there is none).
        **({"submodules": dict(sorted(submodules.items()))} if submodules else {}),
    }
