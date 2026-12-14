# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A functional graph with an external contract: what an author is given instead of a detailed library.

A knowledge library that registers every file, class and function of the original fixes the
original's structure: an author can only shrink function bodies, and the checks written against
those names hold it there. A manifest whose capabilities declare ``surface`` or ``interface``
(a graph-contract manifest) states less on purpose:

- an ``external`` capability lists its external contract in ``interface``: what users of the
  project rely on, one entry a line of text. Names in the wording the author's self-check and
  the test design read:

      Public callable pkg.module.name(parameters) -> annotation
      Public class pkg.module.Name (bases: Base)
      Public name pkg.module.CONSTANT

  (for an ES-module project, what a source file exports: ``Export name of path/to/module.ts (kind)``,
  with ``default`` for a default export; es_entry, es_names)

  and anything else in plain words: a setting and its default, a command and its options, a
  name under which something is registered, a file format, a message users match on;
- an ``internal`` capability states behavior only (its description and features). Where its code
  lives and what its names are is the author's to decide.

Such a manifest carries no detailed library. Its knowledge is what the graph states (knowledge.
build_knowledge: each description and feature a behavior record, each interface entry an
interface record); a library with anything else is refused. The
checks of a job on such a manifest are behavior tests that enter through the external contract
(leaf_test_design), so internal capabilities need no test of their own.

``propose`` reads a project's Python source, and its TypeScript and JavaScript source (es_contract), and
proposes each capability's interface; ``convert`` writes a manifest with it. Both are static: nothing of the
project runs.
"""
from __future__ import annotations

import ast
import builtins
import copy
import io
import posixpath
import re
import string
import tokenize
from collections import deque
from pathlib import Path, PurePosixPath

from . import ecosystems, original_checks

SURFACES = ("external", "internal")
# Interface entries of one capability. A module's whole public interface has to fit: a library of
# small functions exports several hundred names from one module (371 in more-itertools, 484 entries
# with their classes' methods). The bound is the one a test designer's payload has for the names of
# a leaf (leaf_test_design.MAX_EXTERNAL_NAMES); a manifest's entries together stay within what its
# knowledge holds (knowledge.MAX_CONTRACTS, one interface record an entry), which planning checks.
MAX_ENTRIES = 3000
# Interface entries a proposal gives a whole manifest. Each is one record of the manifest's knowledge,
# which holds knowledge.MAX_CONTRACTS (10,000) in all; the rest is left for the behavior records of
# the graph. Where the capabilities together export more, the largest
# give way first, and the proposal says how much it cut (``truncated``).
MAX_TOTAL_ENTRIES = 8000
# Characters of one capability's entries together: what one capability may add to a knowledge
# package that still fits its size limit (knowledge.MAX_BYTES holds every entry several times).
MAX_INTERFACE_TEXT = 1_000_000
MAX_ENTRY = 2000       # characters of one entry
MAX_METHODS = 60       # public methods listed for one class
MAX_SOURCE = 2 * 1024 * 1024
MAX_STEPS = 200_000    # lookups one proposal follows through re-exports
INTERNAL_REASON = "An internal capability: it has no external contract a test could enter through."
_NAMED = re.compile(r"Public (?:callable|class|name) ([A-Za-z_][\w.]*[A-Za-z0-9_])")
_CLASS = re.compile(r"Public class ([A-Za-z_][\w.]*[A-Za-z0-9_])")
# The ecosystems whose source a conversion reads evidence of (propose). What a project's users rely on is read
# out of these and of nothing else: a capability whose source is of another language is not declared internal
# for the want of evidence nobody looked for, and a project that holds none of these is not converted.
EVIDENCE = (ecosystems.PYTHON, ecosystems.NODE)
# The first limitation of a conversion's report, and what it says where ES modules were read as well.
PYTHON_STATIC = "Static and Python only: nothing of the project ran. Review each capability's entries."
RUST_STATIC = ("Static: nothing of the project ran. %sOf Rust, %d files were read by their pub items, pub use "
               "re-exports and test imports, %d of them outside the source (tests, examples, benches). "
               "%sReview each capability's entries.")
# The same where TypeScript or JavaScript was read (static_limitation): what was read of which language.
ES_STATIC = ("Static: nothing of the project ran. %sOf TypeScript and JavaScript, %d files were read by their imports "
             "and exports, %d of them outside the source (tests, examples, scripts): an export is in the contract "
             "where one of those or the package.json takes it. %sNo other language was read. Review each "
             "capability's entries.")
# In a project that holds both: what the second reading changes against a conversion that reads Python alone.
BOTH_READ = ("A capability that owns Python source is converted by it as in a project of Python alone; one that "
             "owns only TypeScript or JavaScript source, which such a conversion leaves without evidence, is "
             "external where one of its exports is taken, and one that owns both has those entries beside its "
             "Python names. ")
# What the report of such a project says of its checks, beside what it says of pytest checks.
ES_CHECKS = ("A check whose command names test files of TypeScript or JavaScript is not taken apart and never left "
             "out: those files were read with every other file outside the source, and each export they import "
             "is in the contract (es_modules.private_names lists the ones that are private by their name). Such a "
             "check is under checks_not_inspected only where its command names no test file that was read: a "
             "command that runs every test, a script, code in the command itself. What that check uses is in "
             "the contract all the same where a file outside the source imports it.")


def static_limitation(modules, es, rs=None):
    """The first limitation of a conversion's report: that nothing ran, and what was read of which
    language. PYTHON_STATIC, as it always was, where no TypeScript, JavaScript or Rust file was read
    (``es``: the proposal's ``es_modules``, ``rs``: its ``rust_modules``); ``modules``: how many
    Python modules were read. Where ES modules were read it says what that changes (BOTH_READ)."""
    if rs and rs.get("files") and not (es and es.get("files")):
        python = ("Of Python, %d modules were read for their public names. " % modules if modules
                  else "")
        return RUST_STATIC % (python, rs["files"], rs["users"], "" if modules else "No other language was read. ")
    if not es or not es.get("files"):
        return PYTHON_STATIC
    python = ("Of Python, %d modules were read for their public names. " % modules if modules
              else "No Python source was read: the project holds none. ")
    return ES_STATIC % (python, es["files"], es["users"], BOTH_READ if modules else "")
# The contract a conversion writes for a capability of a converted manifest whose source it does not read.
# %s: the suffixes of that source.
STRUCTURE_STANDS = ("Everything its %s source files define, under the names and at the paths the original has them: no "
                    "evidence of what users rely on is read of such source, so its structure stands as its own checks see it.")
# What a conversion's report says where it converted nothing. %s: the suffixes of the capabilities' source.
NOT_CONVERTED = ("Nothing was converted: the capabilities of this manifest own %s source, and the conversion reads "
                 "evidence of what users rely on out of Python, TypeScript, JavaScript and Rust source alone. The manifest "
                 "written is the one given, with the keep list applied: no contract was added to it, and a capability "
                 "that declares none holds its author to the original's structure, as the project's own checks need "
                 "it. Give the author its knowledge (build_agent_knowledge).")
# An entry of a capability of an ES-module project: an export of a source file, by the file's path from the
# root. It does not start as a dotted name's entry does, so no reader of Python's names takes a path for one.
ES_ENTRY = re.compile(r"Export (=|[A-Za-z_$][\w$]*) of ((?:[^\s/:]+/)*[^\s/:]+\.(?:ts|tsx|mts|cts|js|jsx|mjs|cjs))(?=\s|\Z)")
# What stands for the exports of an ES-module capability that did not fit its list (MAX_ENTRIES, MAX_TOTAL_ENTRIES):
# nothing is freed by the cut. %d: how many did not fit.
CUT_STANDS = ("Everything else its source files export, under the names and at the paths the original has them: %d "
              "exports that its users take did not fit this list (the conversion's report names them under truncated_names).")
# What planning says of a graph-contract manifest of an ES-module project whose package.json names entry points
# of which no source file was found. %s: the paths as the package.json writes them.
ENTRY_POINTS_NOTICE = ("The package.json names entry points of which no source file was found (%s): what users reach "
                       "through them is fixed only where a test takes it. Add the exports of those files to the "
                       "interface of the capabilities that define them (`Export name of path/to/source.ts`).")


def declared(nodes):
    """Whether raw manifest capabilities declare an external contract (any ``surface`` or ``interface``)."""
    return any(isinstance(node, dict) and ("surface" in node or "interface" in node) for node in nodes or [])


def enabled(manifest):
    """Whether a normalized manifest is a graph-contract manifest."""
    return any("surface" in node for node in (manifest or {}).get("capabilities") or [] if isinstance(node, dict))


# What planning and a review say, beside their result, about a manifest that declares no external contract.
NO_CONTRACT_NOTICE = (
    "This manifest declares no external contract (no capability has a surface or an interface): it holds its "
    "author to the original's structure. nanolize contract-propose (MCP propose_contract) writes a manifest "
    "that fixes only the external contract; the default is to convert first and to plan and review that "
    "manifest. Ignore this notice when the original's structure is to be kept.")


# What planning and a review say, beside their result, about a graph-contract manifest in which selected
# external leaves state their contract in words only and have no check (words_only). The test design takes
# the names a test may use from the entries written as names (names) and the programs it may run from the
# Program entries (program_paths): the designer of such a leaf is given neither, and three such leaves of
# one job ended it without a test. A design of vitest or Jest files takes the exports a test may import from
# the entries written as exports (es_names) and from nothing else: a dotted name tells it nothing, and neither
# does a Program entry, which counts only for a Python file (a conversion writes one for a package.json
# command, and such a designed file starts no process). So the notice names the form of each language, and
# says that of such a Program entry: told the Python forms alone, a host of a TypeScript project had no form
# to write for its leaf (asked about a leaf with the conversion's Program entry, four sessions of four took
# the notice for a false alarm and left the leaf as it was), and a dotted name would take the leaf off this
# list (words_only) and give its designer nothing.
# %s: the leaves, at most MAX_NOTICED of them by name.
WORDS_ONLY_NOTICE = (
    "These external capabilities state their contract in words only and no retained check covers them: %s. "
    "A designed test can enter a capability of Python source only through names written as `Public "
    "callable|class|name dotted.name` or by running a `Program path/to/file.py` entry, and a capability of "
    "TypeScript or JavaScript source only through exports written as `Export name of path/to/file.ts` (a "
    "`Program` entry of such a file lets no designed test in), so each of them is likely to end a job "
    "without a test. Write what its users reach in the form of its source (`Public name pkg.__version__`; "
    "`Export parse of src/index.ts`, with `default` for a default export), map a check "
    "to the capability, or make it internal (no interface entries). Ignore this notice for a capability that "
    "may stay unverified.")
# What notice says after WORDS_ONLY_NOTICE where a leaf it names is of C, C++, Rust or Go by the source it alone
# owns (leaf_test_validity.leaf_languages), and nowhere else. The notice's two forms are Python's and an ES
# module's, so "the form of its source" names nothing a host could write for such a leaf, and the way that
# makes it a leaf with tests of its own language, the build shell, is none of the notice's three: with a shell
# that builds its source words_only leaves it out (a leaf can be on the list although its language has a shell:
# one of C or C++ source whose files a shell of the kind sources does not hold). Said apart, so that the notice of a selection of Python, TypeScript or JavaScript
# source keeps, byte for byte, the words that were settled on real sessions.
# Two renderings, by whether a job of the plan can ask for pytest files (_pytest_files). Where it can, such a
# leaf is asked for them, and a name written in Python's form is what its designer is given: a way in where
# Python reaches the name, which the notice does not know, so it says "from Python" and no more. Where it
# cannot (a project of TypeScript or JavaScript source whose Rust crate builds only a cdylib), nobody is asked
# for tests of the leaf: a name would take it off the list and give it no test, so none is offered there.
WORDS_ONLY_COMPILED_NOTICE = (
    "For a capability of C, C++, Rust or Go source among them there is no entry in the form of its source: what "
    "takes it out of this list is a build shell that builds its source, where one can be declared (the manifest's "
    "`build_shells`), "
    "or a check or, where the job has a pytest command, a name its users reach from Python (`Public callable "
    "pkg.module.name`).")
WORDS_ONLY_COMPILED_NO_PYTEST_NOTICE = (
    "For a capability of C, C++, Rust or Go source among them there is no entry in the form of its source: what "
    "takes it out of this list is a build shell that builds its source, where one can be declared (the manifest's "
    "`build_shells`), "
    "or a check.")
MAX_NOTICED = 20  # capabilities WORDS_ONLY_NOTICE names; the others are counted
# The entries a conversion proposes without evidence, in all (propose): fewer than a contract may hold, since
# nothing says that any of them is relied on.
MAX_PROPOSED_ENTRIES = 400
MAX_CUT_NAMED = 200  # exports of one capability that a report names as cut from its list; the count says how many
# What a conversion's report says of the names it proposes without evidence (propose, convert).
PROPOSED_NOTE = (
    "Nothing shows which names of these packages their users rely on: no __all__ of them lists a name, no Python "
    "file outside the production source uses one, and no check written into the manifest does. The entries are "
    "the names their public modules define themselves (no leading underscore, nothing they import; modules of "
    "the packages only, no test module, setup.py or documentation configuration), and a "
    "__main__ module as a program: a proposal without evidence. Helper functions may be among them, and every "
    "entry that is accepted is kept by the rewrite and gets tests designed for it, which holds the rewrite closer "
    "to the original's structure and costs size: review the entries against what the project documents. They "
    "enter the manifest only when the conversion is asked to accept them (accept_proposed, "
    "--accept-proposed-names; convert again from the manifest you converted or from the one this conversion "
    "wrote): their capabilities are then external and marked interface_proposed, and tests can "
    "be designed for them. Otherwise the capabilities stay internal and the entries are only listed here; to "
    "accept some of them, write those into the manifest by hand.")
# What planning and a review say of a manifest in which such a proposal was accepted; with the capabilities.
PROPOSED_NOTICE = (
    "The external contract of %s is a proposal without evidence (interface_proposed): the conversion found no "
    "name in an __all__, no use from outside the production source and no check that shows which names users rely "
    "on, and listed the public names the modules define. Helper functions may be among them, and each entry is kept by "
    "the rewrite and gets tests designed for it. Review the entries against what the project documents and drop "
    "the ones that are no part of its public surface.")


def words_only(plan):
    """The selected leaves of a graph-contract plan that are external, state their contract in words
    only (no entry written as a name, see names, and no program, see program_paths) and that no
    retained check is mapped to, sorted. Such a leaf's test designer is given no name a test may
    import and no program a test may run.

    Not a leaf of a compiled language whose own source the job's build shell builds (_shelled: the leaf is
    of C or C++, Rust or Go by the source it alone owns, leaf_test_validity.leaf_languages; the job has a
    build shell for that language; and the shell builds the leaf's own source files, which is asked by the
    leaf under a shell of the kind sources alone: see below): the job designs tests of its own language
    for it. A test file of such a language enters through the project's public
    headers, exported items and identifiers, by no entry of this contract: words are all the contract of
    such a leaf can hold, its tests are designed all the same, and making it internal would turn their
    design off. Before, such a leaf was named like every other leaf in words only, with a build shell or
    without.

    Every other leaf is named, a leaf of such source that no file of its own language is designed for too:
    one without a build shell, one whose own source the shell does not build (a shell of the kind sources
    whose patterns hold another leaf's files), and one that owns a script of Python beside its compiled
    source while the manifest does not name the shell (it is Python's by leaf_languages). A job whose one
    command runs pytest files asks such a leaf for them (leaf_test_design.asked), and those are held to the
    contract's names as every pytest file of a graph-contract job is, so the leaf is as likely to end the
    job without a test as a leaf of Python source in words only. An entry or a check takes it off this
    list, and so does a build shell that builds its source, with which it is a leaf of the first kind. (A
    leaf that is Python for a tenth or more of its own source is Python's whatever the manifest names, and
    is named as a leaf of Python source is.)

    Both are read as the job's design step reads them, in the plan's repository (``root``), from files
    alone: no program is started and no toolchain is looked for, so the notice does not turn on the
    machine that plans. The shell is the manifest's entry, else what the toolkit reads from the Cargo.toml
    or the go.mod at the tree's top. The plan's names would not do for it: by its name a Cargo.toml or
    go.mod listed at the project's top is a shell, and the tree gives none of it where it is a workspace
    without a package of its own, a go.mod without a module line, or a crate without a library a program
    can be built against (one that builds only a cdylib). The leaf of such a project is asked for pytest
    files, and is named. A package file that cannot be read or parsed gives no shell either. The names are
    read (leaf_test_design.compiled_started) only where the plan names no root, where its root is no
    directory, and where the reading of the tree raises (_shelled).

    Whether the shell builds the leaf's own source is the design's answer (leaf_test_design.compiled_asked),
    and it is by the leaf only under a shell of the kind sources, whose patterns are held against the
    leaf's files. For Rust and Go the toolkits count every file of the leaf that is there (rust.units and
    go.units ask no crate and no module), so once the job has a shell for the language the design asks
    every leaf of that language for files of its own language, and this list leaves every one of them out,
    also a leaf whose files lie in another crate or module than the shell names. The list follows whom
    the design asks; whether a file built against the named crate can enter such a leaf is not asked here.

    Two things the design step asks are not asked here. Under a shell of the kind cmake, which files the
    shell builds is the answer of a configured build: before the tree's first configuration every source
    file counts, and after it the build's record says. A notice at planning would then turn on whether
    somebody built in this checkout, so every leaf of C and C++ source counts as built under such a shell.
    And the toolchain: a leaf whose shell builds its source and whose compiler is not on the job's PATH is
    left out, although no designer of its language is started for it. That is the machine's to say."""
    from .leaf_test_validity import selected_leaves

    manifest = plan["manifest"]
    external = {node["id"] for node in manifest["capabilities"] if node.get("surface") == "external"}
    checked = {name for check in plan["checks"]["retained"] for name in check["capabilities"]}
    shelled = _shelled(plan)
    return [leaf for leaf in selected_leaves(plan) if leaf in external and leaf not in checked and leaf not in shelled
            and not names(manifest, {leaf}) and not program_paths(manifest, {leaf}) and not es_names(manifest, {leaf})]


def _shelled(plan):
    """The selected leaves of a compiled language whose own source the job's build shell builds
    (words_only), read in the plan's repository where the plan names one that is a directory: the leaves
    that have a shell there (leaf_test_validity.compiled_leaves) and that the design asks for files of
    their own language (leaf_test_design.compiled_asked: a knockout reaches the leaf's own source, which
    is to say that the shell compiles a source file of it; a leaf of headers alone counts). Both read
    files and start nothing: a shell of the kind sources is asked by its patterns, Rust and Go by the
    leaf's own files. A shell of the kind cmake is the one whose answer is a configured build's (the
    toolkit reads the record of the tree's last configuration, and counts every source file before the
    first), so under it every leaf of the language counts, built here or not.

    From the plan's names (leaf_test_design.compiled_started) where the plan names no root, where its
    root is no directory, and where the reading raises. What the job's own readers of the tree catch is
    caught (OSError, ValueError, RuntimeError), and TypeError beside them: a toolkit raises it for a
    package file whose fields are of another type than it expects, and a notice is said beside a plan
    that is already made, so it must not end the call."""
    from .leaf_test_design import compiled_asked, compiled_started
    from .leaf_test_validity import compiled_leaves
    root = plan.get("root")
    try:
        if isinstance(root, (str, Path)) and str(root) and Path(root).is_dir():
            served = compiled_leaves(plan, root)
            built = compiled_asked(plan, root) if served else {}
            return {leaf for leaf, (_, shell) in served.items()
                    if leaf in built or isinstance(shell, dict) and shell.get("kind") == "cmake"}
    except (OSError, ValueError, RuntimeError, TypeError):
        pass
    return set(compiled_started(plan))


def _pytest_files(plan):
    """Whether a job of ``plan`` can ask a capability for pytest files, as far as a plan says it: notice has
    the plan and not the job's leaf test policy. Two facts of the plan are taken, either of which is enough.
    A retained check starts pytest: the job's one command for a designed test file is then pytest's
    (execution._test_template takes it from the first such check). Or the selection holds Python source: the
    one command can then only be pytest's, the retained check's or the owner's test_template, which a Submit
    asks for where a capability's designed tests are pytest files (execution._unconfigured_leaf_steps). In
    the second case the command may still be the owner's to give, which is why the sentence keeps its "where
    the job has a pytest command". A plan with neither fact has vitest's or Jest's command or none, and a leaf
    of C, C++, Rust or Go source is then asked by nobody (leaf_test_design.asked), unless the owner gives a
    pytest command of their own, which no plan shows."""
    from . import verification
    retained = {check["name"] for check in plan["checks"]["retained"]}
    return ecosystems.selection_has_python(plan) or any(
        check["name"] in retained and verification.pytest_program(check["argv"]) is not None
        for check in plan["manifest"]["checks"])


def notice(plan):
    """What planning and a review say, beside their result, about the contract of the plan's
    manifest, or None. It refuses nothing: the manifest is planned and run as it always was.

    NO_CONTRACT_NOTICE for a manifest that declares no external contract. For a graph-contract
    manifest, WORDS_ONLY_NOTICE naming the selected external leaves whose contract is words only
    and that no retained check covers (words_only), when there are any, followed where one of them is of
    a compiled language (leaf_languages) by WORDS_ONLY_COMPILED_NOTICE, or by
    WORDS_ONLY_COMPILED_NO_PYTEST_NOTICE where no job of the plan asks for pytest files (_pytest_files), and
    PROPOSED_NOTICE naming the capabilities of the manifest whose contract is a proposal without evidence that a
    conversion was asked to accept (proposed_contracts), selected or not, when there are any. None where the
    original's measured source holds no Python file and no TypeScript or JavaScript file: the conversion reads
    evidence of nothing else (EVIDENCE) and converts no such project, and a designed test enters through
    Python's names and programs or through an ES module's exports."""
    if (not any(name.endswith((".py", ".rs")) for name in plan["inventory"])
            and not ecosystems.has_source(plan["inventory"], ecosystems.NODE)):
        return None
    if not enabled(plan["manifest"]):
        return NO_CONTRACT_NOTICE

    def listed(found):
        return ", ".join(found[:MAX_NOTICED]) + (" and %d more" % (len(found) - MAX_NOTICED)
                                                 if len(found) > MAX_NOTICED else "")
    found = words_only(plan)
    said = [WORDS_ONLY_NOTICE % listed(found)] if found else []
    if found:
        from . import languages
        from .leaf_test_validity import leaf_languages
        spoken = leaf_languages(plan)
        if any(languages.generator(spoken.get(leaf), "test") == "compiled" for leaf in found):
            said.append(WORDS_ONLY_COMPILED_NOTICE if _pytest_files(plan) else WORDS_ONLY_COMPILED_NO_PYTEST_NOTICE)
    if ecosystems.has_source(plan["inventory"], ecosystems.NODE) and plan.get("root"):
        from . import es_contract
        missing = es_contract.entry_points(plan["root"], plan["inventory"])[1]
        said += [ENTRY_POINTS_NOTICE % listed(missing)] if missing else []
    # Every marked capability of the manifest, selected or not: whoever presses "All features" on the page
    # submits them too. Those the opening selection leaves out are said apart.
    marked, selected = proposed_contracts(plan, everywhere=True), set(proposed_contracts(plan))
    if marked:
        outside = [name for name in marked if name not in selected]
        said.append(PROPOSED_NOTICE % (listed(marked) + (" (of which the selection this plan opens with leaves out "
                                                          + listed(outside) + ")" if outside else "")))
    return " ".join(said) or None


def proposed_contracts(plan, everywhere=False):
    """The selected capabilities of a plan whose external contract is a proposal without evidence
    (``interface_proposed``: propose found nothing that shows which names users rely on, and the
    conversion was asked to accept the names it could list), sorted; with ``everywhere``, those
    of the whole manifest, whatever the plan selects."""
    kept = set(plan["selection"]["kept"])
    return sorted(node["id"] for node in plan["manifest"]["capabilities"]
                  if node.get("interface_proposed") is True and (everywhere or node["id"] in kept))


def node_fields(item):
    """The validated ``surface`` and ``interface`` of one raw capability of a graph-contract manifest.
    A capability that lists entries is external, one that lists none is internal.
    ``interface_proposed`` (true, or left out) marks an external capability whose entries are a
    proposal without evidence that a conversion was asked to accept (propose): it changes nothing
    of what a job does with the entries, and is there for whoever reviews the manifest."""
    from .knowledge import _text

    entries = item.get("interface", [])
    if not isinstance(entries, list) or len(entries) > MAX_ENTRIES or any(
            not isinstance(entry, str) or not entry.strip() for entry in entries):
        raise ValueError(f"Capability interface is a list of at most {MAX_ENTRIES} nonempty entries")
    # A refusal names the capability and the entry's place, never the text (a manifest has dozens of nodes).
    entries = [_text(entry.strip(), f"capability {item.get('id')} interface[{index}]", MAX_ENTRY)
               for index, entry in enumerate(entries)]
    if len(set(entries)) != len(entries):
        raise ValueError("Capability interface lists an entry twice: " + str(item.get("id")))
    if sum(map(len, entries)) > MAX_INTERFACE_TEXT:
        raise ValueError(f"Capability interface holds at most {MAX_INTERFACE_TEXT} characters in all: "
                         + str(item.get("id")))
    surface = item.get("surface", "external" if entries else "internal")
    if not isinstance(surface, str) or surface not in SURFACES:
        raise ValueError("Capability surface must be external or internal")
    if surface == "external" and not entries:
        raise ValueError("An external capability lists its interface: " + str(item.get("id")))
    if surface == "internal" and entries:
        raise ValueError("An internal capability lists no interface: " + str(item.get("id")))
    if "interface_proposed" in item and (item["interface_proposed"] is not True or surface != "external"):
        raise ValueError("Capability interface_proposed is true, for an external capability whose interface is a "
                         "proposal without evidence, or is left out: " + str(item.get("id")))
    return {"surface": surface, **({"interface": entries} if entries else {}),
            **({"interface_proposed": True} if "interface_proposed" in item else {})}


def names(manifest, kept=None):
    """The dotted names the external contract fixes, of the capabilities in ``kept`` (all when None)."""
    return sorted({found.group(1) for node in (manifest or {}).get("capabilities") or []
                   if kept is None or node["id"] in kept
                   for entry in node.get("interface", []) for found in [_NAMED.match(entry)] if found})


def es_entry(path, name, kind=None):
    """The entry that fixes the export ``name`` (``default`` for a default export, ``=`` for the module itself)
    of the source file ``path`` of an ES-module project, with what it is (``kind``: function, class, constant,
    ...) for a reader. The path is written as the tree has it (no ``./``). None for what the form cannot
    hold: a path with white space or a colon in it (the entry ends where its path does, and ``path:export``
    names an export), a path that leaves the tree, a declaration file (it exports nothing that runs), a
    name that is no identifier."""
    path = posixpath.normpath(path) if isinstance(path, str) and path else ""
    entry = "Export " + str(name) + " of " + path + (" (" + kind + ")" if kind else "")
    found = ES_ENTRY.match(entry)
    if found is None or found.group(2) != path or found.group(1) != name or path.startswith(("../", "/")) \
            or ecosystems.is_declaration(path):
        return None
    return entry


def es_names(manifest, kept=None):
    """``path:export`` of every export the external contract fixes ("Export name of path ..."), of the
    capabilities in ``kept`` (all when None), sorted: what a designed vitest file may import of the project."""
    return sorted({posixpath.normpath(found.group(2)) + ":" + found.group(1)
                   for node in (manifest or {}).get("capabilities") or [] if kept is None or node["id"] in kept
                   for entry in node.get("interface", []) for found in [ES_ENTRY.match(entry)]
                   if found and not ecosystems.is_declaration(found.group(2))})


def es_overview(external, limit=None):
    """``external`` (es_names) as a test designer is shown the contract: {file: the exports it fixes there},
    the first ``limit`` names in order."""
    shown = {}
    for name in sorted(external)[:limit]:
        path, _, export = name.rpartition(":")
        shown.setdefault(path, []).append(export)
    return shown


def classes(manifest):
    """The dotted names the external contract lists as classes ("Public class pkg.Name ...")."""
    return {found.group(1) for node in (manifest or {}).get("capabilities") or []
            for entry in node.get("interface", []) for found in [_CLASS.match(entry)] if found}


def overview(external, limit=None):
    """``external`` (names) as a test designer is shown the contract: {module or package: the
    names it holds} ("" holds a name without a module), the first ``limit`` names in order. What
    a listed name itself holds is left out: a class, or a module that is listed, stands for its
    members, as it does where a test's names are judged (outside)."""
    listed, shown, count = set(external), {}, 0
    for name in sorted(listed):
        parts = name.split(".")
        if any(".".join(parts[:end]) in listed for end in range(1, len(parts))):
            continue
        if limit is not None and count >= limit:
            break
        shown.setdefault(".".join(parts[:-1]), []).append(parts[-1])
        count += 1
    return shown


def module_evidence(external):
    """The dotted names under which a contract's names show the project's modules to be imported: the
    leading parts of each name without its last one (the name itself is a callable, a class or a
    constant, never a module by this evidence)."""
    return {".".join(parts[:end]) for parts in (name.split(".") for name in external) for end in range(1, len(parts))}


def program_paths(manifest, kept=None):
    """The Python files the external contract lists as programs ("Program path ..."), of the
    capabilities in ``kept`` (all when None), sorted: the files a user runs. A test designer is
    told the ones of its leaf (leaf_test_design.design_tests)."""
    found = set()
    for node in (manifest or {}).get("capabilities") or []:
        if kept is None or node["id"] in kept:
            for entry in node.get("interface", []):
                path = entry[len("Program "):].split(":", 1)[0].strip() if entry.startswith("Program ") else ""
                if path.endswith(".py"):
                    found.add(path)
    return sorted(found)


def programs(manifest, files, kept=None, imported=()):
    """The dotted modules of the programs the external contract lists ("Program path ..."): running
    one by its module name is in the contract, though no name in it is. ``imported``: the evidence
    for namespace packages, as module_names is given it."""
    named = {module_name(path, files, imported) for path in program_paths(manifest, kept)}
    return {name for name in named if name}


def internal(manifest):
    """The ids of a graph-contract manifest's internal capabilities."""
    return sorted(node["id"] for node in (manifest or {}).get("capabilities") or [] if node.get("surface") == "internal")


def reaching(capabilities, kept):
    """For each selected internal capability, the selected external capabilities that reach it: those
    whose closure holds it, a capability's closure being itself, what it and its closure depend on,
    and the capabilities below any of them in the graph. An internal capability is verified through
    the checks of these; one that none reaches has no behavior the external contract shows."""
    nodes = {node["id"]: node for node in capabilities if node["id"] in kept}
    below = {}
    for node in nodes.values():
        if node.get("parent") in nodes:
            below.setdefault(node["parent"], []).append(node["id"])
    reached = {name: [] for name, node in nodes.items() if node.get("surface") == "internal"}
    for name, closure in _closures(nodes, below).items():
        for inner in closure & set(reached):
            reached[inner].append(name)
    return {name: sorted(found) for name, found in reached.items()}


def _closures(nodes, below):
    """Each selected external capability's closure (see reaching)."""
    found = {}
    for name, node in nodes.items():
        if node.get("surface") != "external":
            continue
        closure, pending = set(), [name]
        while pending:
            current = pending.pop()
            if current in closure or current not in nodes:
                continue
            closure.add(current)
            pending += [*(nodes[current].get("depends_on") or []), *below.get(current, [])]
        found[name] = closure
    return found


def verifiers(capabilities, kept):
    """For each selected internal capability that some external one reaches (reaching), the
    capabilities whose checks show its behavior: everything in the closures that hold it. A check
    of an external group's other members exercises what the group holds."""
    nodes = {node["id"]: node for node in capabilities if node["id"] in kept}
    below = {}
    for node in nodes.values():
        if node.get("parent") in nodes:
            below.setdefault(node["parent"], []).append(node["id"])
    found = {}
    for closure in _closures(nodes, below).values():
        for inner in closure:
            if nodes[inner].get("surface") == "internal":
                found.setdefault(inner, set()).update(closure)
    return {name: sorted(members) for name, members in found.items()}


def _prefixes(external):
    return {".".join(parts[:end]) for parts in (name.split(".") for name in external) for end in range(1, len(parts) + 1)}


# What every module or object has without its source saying so: reading one of these from a name is
# no use of the project beyond that name.
INHERENT = frozenset("__path__ __file__ __name__ __doc__ __dict__ __spec__ __package__ __loader__ __class__ __module__ "
                     "__qualname__ __annotations__ __builtins__ __cached__".split())


def outside(used, external):
    """The names of ``used`` that the external contract does not cover: neither one of its names,
    nor a module or package that holds some, nor a member of one. An attribute every module or
    object has (INHERENT: ``pkg.__path__``, ``pkg.mod.__name__``) is judged as the name it is
    read from."""
    external, within = set(external), _prefixes(external)

    def covered(name):
        parts = name.split(".")
        cut = next((index for index, part in enumerate(parts) if part in INHERENT and index), len(parts))
        parts = parts[:cut]
        name = ".".join(parts)
        return name in within or any(".".join(parts[:end]) in external for end in range(1, len(parts)))
    return sorted(name for name in used if not covered(name))


_DOTTED = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)+\Z")
DYNAMIC = "(dynamic attribute)"   # what a test reads from a project module by a name only known when it runs
STAR, RELATIVE, REBOUND = "*", "(relative import)", "(name bound again)"
COMPUTED = "(computed name)"      # what a test names under a project module in a string only known when it runs


_SCOPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef, ast.ListComp, ast.SetComp, ast.DictComp,
           ast.GeneratorExp)


def _bound(nodes, kind=None):
    """What the statements ``nodes`` bind in the scope they stand in (assignments, loops, with,
    except), not in a function, class or comprehension inside them; with ``kind``, the names their
    global and nonlocal statements declare instead."""
    found, pending = [], list(nodes)
    while pending:
        node = pending.pop()
        if isinstance(node, _SCOPES):
            continue  # a scope of its own
        if kind is not None:
            found += node.names if isinstance(node, kind) else []
        elif isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store):
            found.append(node.id)
        elif isinstance(node, ast.ExceptHandler) and node.name:
            found.append(node.name)
        pending.extend(ast.iter_child_nodes(node))
    return found


def _shadowing(tree, names):
    """How a parsed module scopes the imported names ``names``, as Python does: ``(shadowed, rebound)``.
    ``shadowed`` holds the ids of the Name nodes that are not the import: a name that a function binds
    (a parameter, an assignment, a loop, a with) is that function's own throughout it and in the
    functions inside it, and a comprehension's variable is its own inside the comprehension.
    ``rebound`` are the names the module binds again outside every function, or a function binds as
    a global: from then on they may be something else, which no reading without running can tell."""
    shadowed, rebound_globals = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda)):
            arguments = node.args
            body = node.body if isinstance(node.body, list) else [node.body]
            own = ({item.arg for item in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                          *([arguments.vararg] if arguments.vararg else []),
                                          *([arguments.kwarg] if arguments.kwarg else [])]}
                   | (set(_bound(body)) - set(_bound(body, (ast.Global, ast.Nonlocal))))) & names
            if own:
                shadowed.update(id(inner) for inner in ast.walk(node) if isinstance(inner, ast.Name) and inner.id in own)
            rebound_globals.update(set(_bound(body)) & set(_bound(body, ast.Global)))
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            own = {inner.id for generator in node.generators for inner in ast.walk(generator.target)
                   if isinstance(inner, ast.Name)} & names
            if own:
                shadowed.update(id(inner) for inner in ast.walk(node) if isinstance(inner, ast.Name) and inner.id in own)
    return shadowed, (set(_bound(tree.body)) | rebound_globals) & names


class _Scope:
    """One scope of a parsed module, as Python scopes variables: the module (no ``parent``), a
    function or lambda, a class body, a comprehension. Its own variables are its parameters
    (``given``) and the ``names`` its statements bind in any way (an assignment, a loop, a with,
    an import, a definition, an except clause). ``stored`` counts the times a name is assigned as
    a plain name, ``made`` holds the values that ``name = value`` and ``with value as name`` give
    it. ``handed`` are the names that the global and nonlocal statements of a function or a class
    body hand to another scope. ``bindings`` counts the statements that bind a name in any of
    these ways (a parameter is none), and ``node`` is the definition whose scope it is (None for
    the module and for a comprehension)."""

    def __init__(self, parent=None, kind="module", node=None):
        self.parent, self.kind, self.node = parent, kind, node
        self.given, self.names, self.handed = set(), set(), {}
        self.stored, self.made, self.instances, self.bindings = {}, {}, None, {}

    def binds(self, name):
        """Whether ``name`` is a variable of this scope's own."""
        return name in self.names or name in self.given

    def owner(self, name):
        """The scope whose variable ``name`` is where this scope binds it: its own, unless a global
        statement hands it to the module, or a nonlocal one to the nearest function around that
        binds the name itself (not one that merely stands between) or hands it on in turn; to the
        module where no function does, which Python refuses to compile. To be asked once the
        names of every scope are known (_variables)."""
        scope = self
        while name in scope.handed:
            kind, scope = scope.handed[name], scope.parent
            while scope.parent is not None and (kind == "global" or scope.kind != "function"
                                                or not scope.binds(name) and name not in scope.handed):
                scope = scope.parent
        return scope

    def binder(self, name):
        """The scope whose variable ``name`` is where this scope reads it: the nearest one from here
        outward that binds it, else the module, and the module at once where a global statement
        says so. A class body counts only for the statements of its own: a method sees neither
        the names of its class nor what the class body declares global."""
        scope = self
        while scope.parent is not None:
            if scope is self or scope.kind != "class":
                if scope.handed.get(name) == "global":
                    break
                if scope.binds(name):
                    return scope
            scope = scope.parent
        return scope.owner(name)


def _variables(tree):
    """``(where, scopes)`` for a parsed module: {id of a Name node or of a class definition: the
    scope it stands in}, and every scope (_Scope) with what binds names in it. What stands outside
    a function's or a class's body is the enclosing scope's (decorators, defaults, annotations,
    base classes), and so are the first iterable of a comprehension and a name that ``:=`` binds
    inside one. Nothing is followed by recursion: a long expression nests deeper than Python calls."""
    scopes, where, assigned = [_Scope()], {}, []  # assigned: (scope, name, the value it is made of or None)
    counted = []  # (scope, name) for every statement that binds a name
    pending = [(tree, scopes[0])]
    while pending:
        node, scope = pending.pop()
        inner = {}  # id of a child that stands in a scope of its own -> that scope
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.Lambda, ast.ClassDef)):
            own = _Scope(scope, "class" if isinstance(node, ast.ClassDef) else "function", node)
            scopes.append(own)
            body = node.body if isinstance(node.body, list) else [node.body]
            # A class body's global and nonlocal statements hand a name on as a function's do.
            own.handed = {**dict.fromkeys(_bound(body, ast.Nonlocal), "nonlocal"),
                          **dict.fromkeys(_bound(body, ast.Global), "global")}
            if not isinstance(node, ast.ClassDef):
                arguments = node.args
                own.given.update(item.arg for item in [*arguments.posonlyargs, *arguments.args, *arguments.kwonlyargs,
                                                       *([arguments.vararg] if arguments.vararg else []),
                                                       *([arguments.kwarg] if arguments.kwarg else [])])
            inner = dict.fromkeys(map(id, body), own)
        elif isinstance(node, (ast.ListComp, ast.SetComp, ast.DictComp, ast.GeneratorExp)):
            own = _Scope(scope, "comprehension")
            scopes.append(own)
            for index, generator in enumerate(node.generators):
                pending.append((generator.iter, own if index else scope))
                pending.extend((part, own) for part in [generator.target, *generator.ifs])
            pending.extend((part, own) for part in ast.iter_child_nodes(node) if not isinstance(part, ast.comprehension))
            continue
        elif isinstance(node, ast.NamedExpr):  # name := value in a comprehension binds the name around it
            around = scope
            while around.kind == "comprehension":
                around = around.parent
            pending += [(node.target, around), (node.value, scope)]
            continue
        bound = []  # the names this node binds where it stands
        if isinstance(node, ast.Name):
            where[id(node)] = scope
            if isinstance(node.ctx, ast.Store):
                bound.append(node.id)
                assigned.append((scope, node.id, None))
        elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            bound.append(node.name)
            if isinstance(node, ast.ClassDef):
                where[id(node)] = scope
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            bound += [(alias.asname or alias.name).split(".")[0] for alias in node.names if alias.name != "*"]
        elif isinstance(node, (ast.ExceptHandler, ast.MatchAs, ast.MatchStar)):
            bound += [node.name] if node.name else []
        elif isinstance(node, ast.MatchMapping):
            bound += [node.rest] if node.rest else []
        elif isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            assigned.append((scope, node.targets[0].id, node.value))
        elif isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name):
            assigned.append((scope, node.optional_vars.id, node.context_expr))
        # A name that a global or nonlocal statement hands on is no variable of this scope.
        scope.names.update(name for name in bound if name not in scope.handed)
        counted.extend((scope, name) for name in bound)
        pending.extend((child, inner.get(id(child), scope)) for child in ast.iter_child_nodes(node))
    # Whose variable an assignment binds is known once every scope's names are: a nonlocal name is the
    # variable of the nearest function around that binds it, which may be read after the function inside.
    for scope, name, value in assigned:
        held = scope.owner(name)
        if value is None:
            held.stored[name] = held.stored.get(name, 0) + 1
        else:
            held.made.setdefault(name, []).append(value)
    for scope, name in counted:
        held = scope.owner(name)
        held.bindings[name] = held.bindings.get(name, 0) + 1
    return where, scopes


def _composed(node):
    """Whether an expression puts a string together from parts: an f-string, ``a + b``, ``a % b``,
    ``text.format(...)`` or ``text.join(...)``."""
    return (isinstance(node, ast.JoinedStr) or isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Mod))
            or isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr in {"format", "join"})


def _compared_data(tree):
    """The ids of the strings of a parsed source that are data in a comparison, the constants and
    the expressions that put one together (_composed): an operand of ``==``, ``in`` and the like,
    an element of a tuple, list, set or dict that is one, or part of such a literal that a name
    is bound to once and that is read in comparisons only. Such a string is compared with
    something and resolved by nothing: an assertion that a documentation setting lists
    ``("py:class", "pkg.mod.Name")`` uses no name of the project, while the same string given to
    importlib, mock.patch or a parametrization may be looked up."""
    def strings(node, found):
        pending = [node]
        while pending:
            item = pending.pop()
            if isinstance(item, ast.Constant) or _composed(item):
                found.add(id(item))
            elif isinstance(item, (ast.Tuple, ast.List, ast.Set)):
                pending.extend(item.elts)
            elif isinstance(item, ast.Dict):
                pending.extend([*(key for key in item.keys if key is not None), *item.values])
            elif isinstance(item, ast.Starred):
                pending.append(item.value)

    found, compared, stored, read, literal = set(), set(), {}, {}, {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Compare):
            for operand in [node.left, *node.comparators]:
                strings(operand, found)
                compared.update(id(item) for item in ast.walk(operand) if isinstance(item, ast.Name))
        elif isinstance(node, ast.Name):
            held = stored if isinstance(node.ctx, ast.Store) else read
            held.setdefault(node.id, []).append(id(node))
        elif isinstance(node, (ast.arg, ast.ExceptHandler, ast.alias)):  # bound in another way: not known as one literal
            name = getattr(node, "arg", None) or getattr(node, "name", None) or ""
            stored.setdefault((getattr(node, "asname", None) or name).split(".")[0], []).extend([None, None])
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            literal[node.targets[0].id] = node.value
    for name, value in literal.items():
        if len(stored.get(name, ())) == 1 and read.get(name) and all(item in compared for item in read[name]):
            strings(value, found)
    return found


def uses(source, roots, *, attributes=True, strict=False, modules=None, aliases=None, package=None):
    """The project names a Python source uses: what it imports from the modules under ``roots``
    (top-level module names) and, with ``attributes``, what it reads from them by attribute, through
    the names it gives them (``p = pkg``) and by getattr with a literal name. A name that a
    function's parameter shadows is not followed. None when the source does not parse.

    ``package``: the package the source's relative imports start from (package_of). A relative
    import is then read as the absolute one it stands for (``from ..core import f`` in a file of
    ``pkg.tests`` imports ``pkg.core.f``); without it, it imports nothing of the project.

    ``strict`` (a test that has to enter through the external contract) also lists what cannot be
    told apart from a way around it, each under a name no contract covers: a star import of a
    project module, a relative import, an attribute only known when the test runs (getattr with a
    computed name, vars(), __dict__), a name of an import that the module binds again outside its
    functions, and a string that spells a module of the project or a name such a module binds
    at its top level, as importlib, sys.modules, mock.patch or pytest.importorskip would be given
    (``modules``: the project's {dotted module: names it binds}, module_names; without it no
    string is looked at). A setting's key or a file's name that merely starts like a module is
    neither, and a string that is data in a comparison (_compared_data) spells a name without
    using it.

    ``aliases``: {name the source binds: the project name it stands for}, for the names it takes
    from a test-side module that binds them to names of the project (test_side_aliases); they are
    followed like the names it imports from the project itself."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError, RecursionError):
        return None
    given = set(aliases or ())  # a test-side module's name for one of the project's is the better reading
    aliases, used = dict(aliases or {}), set()
    data = _compared_data(tree) if strict and modules else ()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".")[0] in roots:
                    used.add(alias.name)
                    aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom):
            if node.level and strict:
                used.add(RELATIVE)
            module = _relative(package, node.level, node.module) if node.level else node.module
            if not module or module.split(".")[0] not in roots:
                continue
            for alias in node.names:
                if alias.name == "*":
                    used.add(module + "." + STAR if strict else module)
                else:
                    used.add(module + "." + alias.name)
                    if not (node.level and (alias.asname or alias.name) in given):
                        aliases[alias.asname or alias.name] = module + "." + alias.name
    if not attributes:
        return used
    shadowed, rebound = _shadowing(tree, set(aliases))
    # A name the module itself binds again outside every function may be something else from then on,
    # which no reading without running can tell from the import. A lenient reading stops following
    # it; a strict one keeps following it and says that the name was bound again.
    stored = [node.id for node in ast.walk(tree) if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Store)]
    stored += [node.name for node in ast.walk(tree) if isinstance(node, ast.ExceptHandler) and node.name]
    for name in rebound:
        if strict:
            used.add(aliases[name] + "." + REBOUND)
        else:
            del aliases[name]

    def dotted(node):
        """The project name an expression reads, or None: an import's name, or attributes of one."""
        chain = []
        while isinstance(node, ast.Attribute):
            chain.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in aliases and id(node) not in shadowed:
            return ".".join([aliases[node.id], *reversed(chain)])
        return None

    given = {}
    for _ in range(4):  # other names for what was imported: p = pkg, core = pkg.core
        before = len(aliases)
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
                given.setdefault(node.targets[0].id, []).append(dotted(node.value))
        for target, values in given.items():
            # Another name for it where every binding of the name gives it the same project name.
            if target not in aliases and values[0] and len(set(values)) == 1 and stored.count(target) == len(values):
                aliases[target] = values[0]
        given.clear()
        if len(aliases) == before:
            break
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            name = dotted(node)
            if name:
                used.add(name.rsplit(".__dict__", 1)[0] + "." + DYNAMIC if strict and node.attr == "__dict__" else name)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"getattr", "hasattr", "vars"}:
            name = dotted(node.args[0]) if node.args else None
            if name and node.func.id != "vars" and len(node.args) > 1 and isinstance(node.args[1], ast.Constant) \
                    and isinstance(node.args[1].value, str):
                used.add(name + "." + node.args[1].value)
            elif name and strict:
                used.add(name + "." + DYNAMIC)
        elif strict and modules and isinstance(node, ast.Constant) and isinstance(node.value, str) \
                and _DOTTED.match(node.value) and id(node) not in data:
            parts = node.value.split(".")
            module = next((".".join(parts[:end]) for end in range(len(parts), 0, -1) if ".".join(parts[:end]) in modules), None)
            if module == node.value or module and parts[len(module.split("."))] in modules[module]:
                used.add(node.value)
    return used


# A namedtuple's own methods: public, though they start with an underscore.
_TUPLE_NAMES = frozenset({"_asdict", "_replace", "_fields", "_make", "_field_defaults"})
MAX_HELPERS = 200  # test modules followed from one check's files
DEFINITE = frozenset({"import", "attribute"})  # the forms of private_structure a reading is certain of
# How the contract states a name that a kept check reaches by an inferred form (convert).
STATED_NAME = " (a kept check of the original reads or replaces it under this name)"
STATED_ATTRIBUTE = " (an attribute of its instances: a kept check of the original reads or replaces it)"
MAX_SPELLED = 64  # expressions a reading follows to put one string together
# The calls that import or find a module by its name in a string, those of them that take a name
# relative to a package, and with them the calls that replace what a dotted string names.
_IMPORT_CALLS = frozenset({"import_module", "__import__", "importorskip", "find_spec", "resolve_name"})
_RELATIVE_CALLS = frozenset({"import_module", "find_spec", "resolve_name"})
_NAME_CALLS = _IMPORT_CALLS | {"patch", "setattr", "delattr"}


def _spelled(node, module_of, value_of):
    """What the string an expression spells is put together from, as far as a reading can tell:
    ``(parts, inner)``. ``parts`` are in the string's order, each ``(text, whole)``: the text of
    the part, None for one that is only known when the code runs, and whether the text is a
    module's whole name. Read are a string constant; an f-string (a field with a conversion or a
    format is not known); ``a + b``; ``"%s.x" % a`` and ``"{}.x".format(a)`` where the format is a
    constant and the placeholder plain; ``".".join([a, b])`` with a constant separator and a list
    or tuple written out; ``module.__name__`` where ``module_of(expression)`` gives the dotted
    name of a module of the project (a class's ``__name__`` is not its dotted name); and a name
    for which ``value_of(name)`` gives the one expression it is bound to. Nothing is followed by
    recursion, and at most MAX_SPELLED expressions are: what lies beyond is not known.

    ``inner`` holds the ids of the expressions inside ``node`` that put a part of it together
    (_composed): a caller that judges the string as a whole does not judge those as strings of
    their own. What a name is bound to stands elsewhere and is not among them."""
    parts, inner, steps = [], set(), 0
    pending = [(node, True)]  # what is still to read, last first, and whether it stands inside ``node``
    while pending:
        item, inside = pending.pop()
        steps += 1
        if steps > MAX_SPELLED:
            parts.append((None, False))
            break
        if inside and item is not node and isinstance(item, ast.AST) and _composed(item):
            inner.add(id(item))
        module = module_of(item.value) if isinstance(item, ast.Attribute) and item.attr == "__name__" else None
        value = value_of(item) if isinstance(item, ast.Name) else None
        following = None
        if isinstance(item, str):
            parts.append((item, False))
        elif isinstance(item, ast.Constant) and isinstance(item.value, str):
            parts.append((item.value, False))
        elif isinstance(item, ast.JoinedStr):
            following = [field.value if isinstance(field, ast.FormattedValue) and field.conversion == -1
                         and field.format_spec is None else field for field in item.values]
        elif isinstance(item, ast.BinOp) and isinstance(item.op, ast.Add):
            following = [item.left, item.right]
        elif isinstance(item, ast.BinOp) and isinstance(item.op, ast.Mod) and _is_text(item.left):
            following = _interpolated(item.left.value, item.right)
        elif _composed(item) and isinstance(item, ast.Call) and _is_text(item.func.value):
            following = (_formatted if item.func.attr == "format" else _joined)(item.func.value.value, item)
        elif module:
            parts.append((module, True))
        elif value is not None:
            pending.append((value, False))
        else:
            parts.append((None, False))
        pending.extend((part, inside) for part in reversed(following or []))
    return parts, inner


def _is_text(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, str)


def _interpolated(text, right):
    """What ``text % right`` is put together from, in order: the text between its placeholders, for
    each ``%s`` the expression it takes, and None for a placeholder of any other kind, or for
    each of them where their number is not that of the values written out."""
    pieces = re.split(r"%(.)", text)
    values = list(right.elts) if isinstance(right, ast.Tuple) else [right]
    marks = pieces[1::2]
    plain = all(mark in {"s", "%"} for mark in marks) and marks.count("s") == len(values)
    found, taken = [pieces[0]], iter(values)
    for mark, after in zip(marks, pieces[2::2]):
        found += ["%" if mark == "%" else next(taken) if plain else None, after]
    return found


def _formatted(text, call):
    """What ``text.format(...)`` is put together from, in order: the text between its fields, for
    a plain field (``{}``, ``{0}``, ``{name}``) the argument it takes, and None for a field with
    a conversion, a format or a lookup, or for each of them where the call unpacks its arguments
    or the text is no format."""
    try:
        fields = list(string.Formatter().parse(text))
    except ValueError:
        return [None]
    unpacked = any(isinstance(item, ast.Starred) for item in call.args) or any(item.arg is None for item in call.keywords)
    named = {item.arg: item.value for item in call.keywords}
    found, position = [], 0
    for literal, field, layout, conversion in fields:
        found.append(literal)
        if field is None:
            continue
        value = None
        if not unpacked and not layout and conversion is None:
            if field == "" or field.isdigit():
                index = position if field == "" else int(field)
                position += field == ""
                value = call.args[index] if index < len(call.args) else None
            else:
                value = named.get(field)
        found.append(value)
    return found


def _joined(separator, call):
    """What ``separator.join(...)`` is put together from, in order, where the call is given one
    list or tuple that is written out; else one part that is not known."""
    items = call.args[0].elts if len(call.args) == 1 and not call.keywords and isinstance(
        call.args[0], (ast.List, ast.Tuple)) else None
    if items is None or any(isinstance(item, ast.Starred) for item in items):
        return [None]
    found = []
    for index, item in enumerate(items):
        found += [separator, item] if index else [item]
    return found


def _known(parts):
    """``(text, beginning, whole)`` for the parts of a string (_spelled): the string where every
    part of it is known, else None; the text it begins with, up to its first part that is not
    known; and whether that beginning ends with a module's whole name."""
    known = parts[:next((index for index, (text, _) in enumerate(parts) if text is None), len(parts))]
    beginning = "".join(text for text, _ in known)
    return (beginning if len(known) == len(parts) else None), beginning, bool(known) and known[-1][1]


def without_dunders(name):
    """The dotted ``name`` without its dunder parts, every one of them: what every module and
    object has (``x.__class__._pool`` is ``Cls._pool``), a name of that form which a module binds
    itself (``pkg._util.__version__`` is ``pkg._util``) and a module's own name
    (``pkg.__main__.run`` is ``pkg.run``). A reading of a test asks unstated_private of the name it
    gives (private_structure), also where the contract states the name with the part in it; a
    repair asks of the name as it is and of this one (repair_policy._private)."""
    return ".".join(part for part in name.split(".") if not (part.startswith("__") and part.endswith("__")))


def unstated_private(name, external=(), modules=(), within=None):
    """The private name that the dotted ``name`` (without dunder parts: without_dunders) reaches
    and the external contract does not state, or None: the one answer to whether a name is
    private structure, for whoever asks it. A reading of a test asks it of every name the test
    uses (private_structure, whose docstring says the rule: what a private part is, how far a
    private name is given, what a listed module stands for), which is how a conversion and the
    freeze audit judge a check; a repair asks it of the name that an error of a failed check
    says is missing (repair_policy).

    ``external``: the names of the contract; none for a manifest that declares no contract, where
    a private part alone decides. ``modules``: the dotted names of the project's modules, as far
    as the caller knows them (private_structure's ``bound``); without them a private module is
    not told from any other private name. ``within``: _prefixes(external), from a caller that
    asks of many names."""
    external = external if isinstance(external, (set, frozenset)) else set(external)
    within = _prefixes(external) if within is None else within

    def hidden(part, last):
        return (part.startswith("_") and part != "_" and not (part.startswith("__") and part.endswith("__"))
                and not (len(part) > 2 and part.endswith("_")) and not (last and part in _TUPLE_NAMES))
    parts = name.split(".")
    size = len(parts)
    modular = next((end for end in range(size, 0, -1) if ".".join(parts[:end]) in modules), 0)
    first = next((index for index in range(size) if hidden(parts[index], index == size - 1)), None)
    if first is None:
        return None
    if first >= modular:  # a private name a module binds, or an attribute behind one: up to itself
        reached = parts[:first + 1]
    else:  # a private module: its member, up to a private part of that; the module itself where no member is
        # named; and nothing where no part behind the module is private and the contract lists the module itself
        # or a package above it that holds every private part of its name (a submodule is a member of its package)
        later = next((index for index in range(modular, size) if hidden(parts[index], index == size - 1)), None)
        last = max(index for index in range(modular) if hidden(parts[index], index == size - 1))
        if later is None and any(".".join(parts[:end]) in external for end in range(last + 1, modular + 1)):
            return None
        reached = parts[:later + 1] if later is not None else parts[:min(size, modular + 1)]
    reached = ".".join(reached)
    return None if reached in within else reached


def private_structure(tree, modules, external, classes=None, bound=None, tests=(), places=None, aliases=None,
                      unknown=False, loaded=None, members=None, package=None):
    """{project name: the form it was found in} for every name through which a parsed test is coupled
    to private structure, for a graph-contract manifest. One definition for conversion (convert) and
    for the freeze audit (leaf_assignment.static_evidence), which judge by the form and by whose file it is.

    A private name is one a part of which starts with an underscore and that the external contract
    ``external`` (its names) does not state; ``modules`` are the project's. No private part: a
    dunder, a name of the form ``_x_`` (an Enum's own: ``_value_``, ``_member_map_``), ``_`` alone
    (a translation function), and at a name's end a namedtuple's method (``_replace``, ``_fields``).
    The forms a reading is certain of (DEFINITE): in a check's own code conversion leaves
    the check out for one, and the audit flags it structure_coupled_test, which keeps it from
    counting as a leaf's test:

    - ``import``: the test imports a private name;
    - ``attribute``: it reads, calls or assigns a private attribute off a name it imported.

    The forms a reading infers, for which conversion keeps the check and states the name in the
    contract, so that its author keeps it and the audit, which takes a stated name as no private
    structure, flags nothing (unstated, they are the audit's inferred_structure_coupling, a
    warning that leaves the check valid). Whatever a file shared with other tests uses, in any
    form, is treated the same way (_reached; the audit's inherited_structure_coupling):

    - ``instance``: a private attribute off an instance the test made (``x = Target(...)``, where
      Target is one of ``classes``, the names the contract lists as classes: what a function
      returns is of no known class. Without ``classes``, a call of any project name). The
      variable is one that is only ever bound to a call of that one name, in the scope whose
      variable it is (_variables): a variable that a function binds is that function's alone,
      and the module's is every function's that binds no variable of that name. Two tests that
      each call an object of their own ``it`` are read apart. A parameter that its function does
      not bind again is read by the whole file instead: an instance where every binding of its
      name anywhere in the file is a call of the one name (a fixture that binds a variable of its
      own name and returns it, or a variable of the module, beside the test that takes it). An
      instance of a class the file derives from a class of the project (``derived``) is one of
      that class of the project;
    - ``derived``: a private attribute through a class that the test file itself derives from a
      class of the project (``class Sub(Target)``, in any scope, also a class of such a class):
      ``Sub._pool``, ``getattr(Sub, "_pool")``, and in the class's own methods ``self._pool``,
      ``cls._pool`` and ``super()._pool``, are read as ``Target._pool``, where the project's
      source shows that Target binds ``_pool`` (``members``: class_members; the first of the
      class's bases of the project that does). An attribute that the project's class is not
      seen to bind is no name of the project for certain: the test's own marker on an
      instance of its own class, an attribute of a base outside the project
      (``_testMethodName`` of a unittest.TestCase that the project's class derives from).
      Without ``members`` nothing is read through a class of the file. Not an attribute that
      the file binds itself either: in the body of the class or of a class of the file above
      it, by ``self.name = ...`` in one of their methods, or by assigning ``Sub.name``
      anywhere (for ``super()``, in a class above alone). A class is read this way only where
      every base of it is a name of the project, ``object`` or such a class of the file, it
      has no metaclass or other keyword, and its name is bound once: a class from elsewhere
      may be what defines the attribute;
    - ``named``: a name given as a string to getattr (without a default), setattr, delattr,
      monkeypatch.setattr/delattr or mock.patch.object: a private one, or one the call replaces
      that the contract does not cover;
    - ``spelled``: a string that spells a private name of the project (importlib), or the name
      mock.patch is given when the contract does not cover it. A string counts only where it
      spells a module of the project or a name such a module binds or finds among the builtins
      (``bound``: {module: the names it binds}, module_names; without it no string is looked at): a logger's name or an
      expected value that merely starts like a module is no use of one, and neither is a string
      that is data in a comparison (_compared_data). A string that the test puts together is
      read as the string it spells where a reading can tell (_spelled: an f-string, ``+``,
      ``%``, ``.format``, ``.join``, a module's ``__name__``, a variable that is bound once),
      and so is a name relative to a package (``import_module(".x", package=pkg.__name__)``,
      one dot); the string as a whole is the name, not the parts it is put together from;
    - ``assigned``: an attribute outside the contract that the test assigns or deletes.

    With ``unknown`` (a caller that judges one test: is it public), one form more, under a name
    that nothing can state, ``<module>.(computed name)`` (COMPUTED):

    - ``computed``: a string that is only known when the test runs, that certainly starts with a
      module of the project (``f"pkg.{backend}"``, ``pkg.__name__ + suffix``) and is given to
      what looks a name up: import_module, __import__, importorskip, find_spec, resolve_name,
      mock.patch, monkeypatch.setattr/delattr, or the subscript of ``sys.modules``. It may name
      a private module, so the test is not called public. A reading of a whole check and the
      freeze audit leave it out: a check would be held to a name nobody can state. Not seen in
      either reading: ``getattr(obj, variable)``, and a name that a function puts together.

    An imported name is followed as Python scopes it (_shadowing): not where a function's own
    parameter or variable of that name hides it (a fixture called like the import), nor after the
    module binds the name again. A name under a test-side module (``tests``: their dotted names,
    as for a package's own tests/_helpers.py) is no name of the project. hasattr, and getattr
    with a default, only ask whether a name is there. Dunder parts are left out of a name
    (``x.__class__._pool`` is ``Cls._pool``). A private name is given up to itself
    (``pkg.Writer._file`` for ``writer._file.write``): what lies behind it is private with it. A
    private module (known from ``bound``) is no end: its member is named, so that stating
    ``pkg._util.clamp`` states neither the module's other members nor leaves the author guessing
    which one a check needs. A private module that the contract lists itself (``Public name
    pkg._util``) stands for its members, as a listed class or module does for a designed test
    (outside): ``pkg._util.clamp`` is no private name then, in any form, so an original test may
    use it as a designed test may. A submodule is such a member, with what it holds in turn:
    where the contract lists a private package (``Public name pkg._impl``), neither
    ``pkg._impl.api`` nor ``pkg._impl.api.go`` is a private name, whether ``bound`` holds the
    submodule or not (a compiled one is no Python file, and ``bound`` has none of it). What a
    listed module does not stand for is a member whose own name is private
    (``pkg._util._hidden``; ``pkg._impl._deep`` and what that holds): that is a private name of
    its own, which the contract states or does not. A module of which the contract lists a
    member only is not listed.

    This judge and the gates of a designed test (design_static.static_reasons with the
    contract's list, and outside) do not answer alike everywhere, and did not before a listed
    module stood for its members. Among the ways in which they differ:

    - How far a listed name reaches. Behind a private module that ``bound`` holds the member is
      named and asked, as said above. Any other private name (a private class, a private name
      of a module, a module that is no Python file) is given up to itself, and where the
      contract lists it, or a listed name lies in it, nothing behind it is asked here. So
      ``pkg._util._Helper._cache`` is no private name where the contract lists
      ``pkg._util._Helper``, neither that nor ``pkg._util._Helper.other`` where it lists only
      ``pkg._util._Helper.run``, and ``pkg._speedups._hidden`` is none where it lists a
      compiled ``pkg._speedups``. The gates refuse each: the static gate a private part that
      is not on the list with what it lies in, the contract's gate a name that is neither
      listed nor lies above or under a listed one. The other way round, where the contract
      lists a package beside one member of a private module in it, the gates take another
      member of that module (each private part lies in a listed name, and the name lies under
      the listed package), and this judge names it.
    - What a private part is. A name of the form ``_x_``, ``_`` alone and a namedtuple's
      method at a name's end are none here; to the static gate each is a private name
      (``Color.RED._value_``, ``Point._replace``, ``pkg.i18n._``).
    - Which use is read as a listed name. This judge follows an instance the test made to
      its class (``t._pool`` for a listed ``pkg.core.Target._pool``), leaves the dunder parts
      out of a chain (``Reader.__class__._pool``) and reads a relative import as the absolute
      one. The static gate takes a private name as listed only where the file's text shows it
      to be that name, and refuses these uses; it also refuses an underscore name that the
      file itself gives an import (``import pkg._util as _u``), whatever is listed.

    Not seen: an object a fixture, a parameter or a function hands the test, but for a parameter
    whose name the file binds to one class (the form ``instance``).

    ``places``, a dict when given, is filled with {name: the lines it was found on}: where in the
    file a name is used, for a caller that judges the file's tests one by one (recovered_tests).

    ``aliases``: {name the file binds: the project name it stands for}, for the names it takes
    from a test-side module that binds them to names of the project (test_side_aliases: a test
    package whose __init__.py says ``import tomli as tomllib``, and a test that says ``from .
    import tomllib``). They are followed like the names the file imports from the project itself.

    ``loaded``, a set when given, takes the names of the project that the test imports or runs by
    a name in a string, private or not: the module given to import_module, __import__,
    importorskip, find_spec or resolve_name in a string that a reading can tell; the module
    after ``-m`` in a command of a Python interpreter that the test writes out (a list, a tuple
    or the arguments of a call, with the interpreter before the flag: ``[sys.executable, "-m",
    "pkg.cli"]``; for a package its ``__main__`` module, which is what ``-m pkg`` runs); and
    what the Python source after ``-c`` in such a command uses of the project (uses). What the
    text needs beside its import statements, and what shows that it drives the project, for a
    caller that asks either.

    ``package``: the package the file's relative imports start from (package_of). A relative import
    of the project is read as the absolute one it stands for: ``from ..core import _g`` in a test of
    ``pkg.tests`` imports ``pkg.core._g``, as ``from pkg.core import _g`` does. Without it a relative
    import is not followed.
    """
    external, tops = set(external), {module.split(".")[0] for module in modules}
    within, bound = _prefixes(external), bound or {}

    def test_side(name):
        parts = name.split(".")
        return any(".".join(parts[:end]) in tests for end in range(1, len(parts) + 1))

    def target(name):
        return (name.split(".")[0] in tops and not test_side(name)
                and any(name == module or name.startswith(module + ".") for module in modules))

    plain = without_dunders

    def private(name):
        """The private name that ``name`` (without dunder parts) reaches and the contract does not state, or None."""
        return unstated_private(name, external, bound, within)

    def spells(value):
        """Whether a dotted string names a module of the project or a name one binds, a builtin among
        them: mock.patch("pkg.mod.open") replaces the open that the module's own code calls."""
        parts = value.split(".")
        module = next((".".join(parts[:end]) for end in range(len(parts), 0, -1) if ".".join(parts[:end]) in bound), None)
        if module is None or module == value:
            return module is not None
        name = parts[len(module.split("."))]
        return name in bound[module] or hasattr(builtins, name)

    aliases, found = dict(aliases or {}), {}

    def note(name, form, node):
        if found.get(name) not in DEFINITE:
            found[name] = form
        if places is not None:
            places.setdefault(name, set()).add(node.lineno)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if target(alias.name):
                    aliases[alias.asname or alias.name.split(".")[0]] = alias.name if alias.asname else alias.name.split(".")[0]
                    if private(plain(alias.name)):
                        note(private(plain(alias.name)) if bound else alias.name, "import", node)
        elif isinstance(node, ast.ImportFrom):
            module = _relative(package, node.level, node.module) if node.level else node.module
            for alias in node.names if module and target(module) else ():
                full = module + "." + alias.name
                if alias.name != "*" and not test_side(full):
                    aliases[alias.asname or alias.name] = full
                    if private(plain(full)):
                        note(private(plain(full)) if bound else full, "import", node)
    shadowed, rebound = _shadowing(tree, set(aliases))
    for name in rebound:  # bound again by the module itself: it may be something else from then on
        del aliases[name]

    def chain(node, known):
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if isinstance(node, ast.Name) and node.id in known and id(node) not in shadowed:
            return ".".join([known[node.id], *reversed(parts)])
        return None

    where, scopes = _variables(tree)
    # A name that the module binds once, by a plain assignment at its top, to a class of the project or to
    # another such name (``Alias = Base``, ``Kind = pkg.Base``) stands for it, as an imported name does.
    # Nothing more is followed: not a name bound again, under a condition or in a function, and not a name
    # for anything but a class (``base = pkg.__name__`` is a value, read where a string is put together).
    def a_class(name):
        return name is not None and (name in (classes or ()) or members is not None and members(name) is not None)
    for _ in range(MAX_ALIAS_STEPS):
        new = {node.targets[0].id: chain(node.value, aliases) for node in tree.body
               if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
               and node.targets[0].id not in aliases and scopes[0].bindings.get(node.targets[0].id) == 1
               and a_class(chain(node.value, aliases))}
        if not new:
            break
        aliases.update(new)
        shadowed |= _shadowing(tree, set(new))[0]
    data = _compared_data(tree)
    # What the whole file binds each name to, whichever scope's variable it is: how a parameter is read.
    anywhere = _Scope()
    for scope in scopes:
        for name, count in scope.stored.items():
            anywhere.stored[name] = anywhere.stored.get(name, 0) + count
        for name, values in scope.made.items():
            anywhere.made.setdefault(name, []).extend(values)

    # The classes the file defines, by the scope whose variable their name is: one that the scope
    # binds once is known by its name wherever that variable is read.
    defined = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            scope = where[id(node)].owner(node.name)
            defined[id(scope), node.name] = node if scope.bindings.get(node.name) == 1 and node.name not in scope.given else None

    def class_of(node):
        """The class of the file that an expression names, or None: a name that is bound once, by a
        class statement, in the scope whose variable it is where the expression stands."""
        if not isinstance(node, ast.Name) or id(node) not in where or id(node) in shadowed:
            return None
        return defined.get((id(where[id(node)].binder(node.id)), node.id))

    # What the file assigns to a class of its own from outside it (``Sub.name = ...``) is that class's too.
    set_on = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.ctx, (ast.Store, ast.Del)) and class_of(node.value) is not None:
            set_on.setdefault(id(class_of(node.value)), set()).add(node.attr)
    # {id of a class of the file: (the project names it derives from, the attributes that it and the
    # classes of the file above it bind, those of the classes above alone)}, for each class all of
    # whose bases are known: a name of the project, ``object``, or a class of the file that is known
    # in turn (a class of a class of the file, as far as four of them).
    lineage = {}
    for _ in range(4):
        before = len(lineage)
        for node in defined.values():
            if node is None or id(node) in lineage or node.keywords:
                continue
            bases, above = [], set()
            for base in node.bases:
                base = base.value if isinstance(base, ast.Subscript) else base  # Target[int]: the class Target
                name, parent = chain(base, aliases), class_of(base)
                if name:
                    bases.append(name)
                elif parent is not None and id(parent) in lineage:
                    bases += lineage[id(parent)][0]
                    above |= lineage[id(parent)][1]
                elif not (isinstance(base, ast.Name) and base.id == "object"):
                    break
            else:
                lineage[id(node)] = (bases, _class_binds(node) | set_on.get(id(node), set()) | above, above)
        if len(lineage) == before:
            break

    def instances(scope):
        """{variable: (the project name, the class of the file it was made of or None)} for the
        instances the test made among the variables of ``scope``: a name that the scope only
        ever binds to a call of one project name, or of one class that the file derives from a
        class of the project (an instance of that class of the project then). Each scope is
        judged by its own bindings (more-itertools: two test methods each called an object of
        their own ``it``, and read over the whole file the name stood for no one class)."""
        if scope.instances is None:
            scope.instances = {}
            for name, values in scope.made.items():
                called = set()
                for value in values:
                    made = class_of(value.func) if isinstance(value, ast.Call) else None
                    bases = lineage.get(id(made), ([],))[0] if made is not None else []
                    called.add((bases[0], id(made)) if bases else
                               (chain(value.func, aliases), None) if isinstance(value, ast.Call) else (None, None))
                if name not in aliases and len(called) == 1 and (None, None) not in called \
                        and scope.stored.get(name) == len(values):
                    project, made = called.pop()
                    if project and (made is not None or classes is None or project in classes):
                        scope.instances[name] = (project, made)
        return scope.instances

    def read(node, last=None):
        """(the project name an expression reads, how), or (None, None): ``how`` is None for a
        name off one the file imported, ``instance`` off an instance, ``derived`` through a
        class the file derives from a class of the project. ``last`` is one more attribute, read
        off the expression by its name (getattr). An instance is known by the variable that the
        expression's leading name is where it stands. A parameter that its function does not
        bind again is of no class by its own scope: what it is handed is made elsewhere
        (pytest's ``def obj(): obj = Target(); return obj`` beside ``def test_a(obj)``). It is
        read by what the whole file binds its name to, but for the first parameter of a method
        of a class the file derives from the project's, which is that class or an instance of
        it. An attribute that such a class binds itself is the file's own (lineage)."""
        attributes, first = [], node
        while isinstance(first, ast.Attribute):
            attributes.append(first.attr)
            first = first.value
        attributes = [*reversed(attributes), *([last] if last else [])]
        if isinstance(first, ast.Name) and first.id in aliases and id(first) not in shadowed:
            return ".".join([aliases[first.id], *attributes]), None
        base = made = how = None  # the project name the expression starts from, and the class of the file it does through
        above = isinstance(first, ast.Call) and isinstance(first.func, ast.Name) and first.func.id == "super" \
            and not first.args and not first.keywords
        leading = first.func if above else first
        if not isinstance(leading, ast.Name) or id(leading) not in where or id(leading) in shadowed:
            return None, None
        inside = where[id(leading)]
        scope = inside if above else inside.binder(leading.id)
        handed = not above and leading.id in scope.given and leading.id not in scope.names
        # The class of the file that the expression starts from: by its name, or in one of its
        # methods by super() or by the parameter that the method is given its object or class in.
        through = (scope.parent.node if scope.kind == "function" and scope.parent.kind == "class" and (
            above or handed and _receiver(scope.node) == leading.id) else None if above else class_of(leading))
        if through is not None and lineage.get(id(through), ([],))[0]:
            made, how = id(through), "derived"
        elif not above:
            base, made = instances(anywhere if handed else scope).get(leading.id, (None, None))
            how = "instance"
        if made is not None:
            # Read off the class of the project that is seen to bind the attribute, and off none where the
            # file binds it itself or the project's source does not show who does.
            bases, bound_here, bound_above = lineage.get(made, ([], set(), set()))
            named = next((name for name in attributes if not (name.startswith("__") and name.endswith("__"))), None)
            base = None if members is None or named is None or named in (bound_above if above else bound_here) else next(
                (item for item in bases if named in (members(item) or ())), None)
        return (".".join([base, *attributes]), how) if base and attributes else (None, None)

    def judge(node, name, how, form, replaced):
        name = name and plain(name)
        if name and test_side(name):
            return  # the tests' own, also where a name reaches it through an alias
        if name and private(name):
            note(private(name), how or form, node)
        elif name and replaced and not how and name not in within and outside([name], external):
            note(name, "assigned" if form == "attribute" else form, node)

    def module_of(node):
        """The dotted name of the module of the project that an expression names, or None."""
        name = chain(node, aliases)
        return name if name in bound else None

    def value_of(node):
        """The one expression that a name is bound to where it is read: a variable that is bound
        once, by an assignment, in the scope whose variable it is. None for any other name."""
        if id(node) not in where or node.id in aliases:
            return None
        scope = where[id(node)].binder(node.id)
        values = scope.made.get(node.id, ())
        return values[0] if len(values) == 1 and scope.bindings.get(node.id) == 1 and node.id not in scope.given else None

    read_already = set()  # the expressions inside a string that was read as a whole

    def spelled(node, package=None):
        """(the string an expression spells, None) where a reading can tell it, else (None, the
        name of the project that the string certainly starts with, or None): what it begins
        with up to a dot, or up to the end of a module's ``__name__``. With ``package``, a
        string that begins with one dot is a name relative to that package's
        (import_module(".x", package=...)), and one that begins with more is not followed.
        What a known string is put together from is not judged again as strings of its own."""
        parts, inner = _spelled(node, module_of, value_of)
        if package is not None and _known(parts)[1].startswith("."):
            if _known(parts)[1].startswith(".."):
                return None, None
            parts = _spelled(package, module_of, value_of)[0] + parts
        text, start, whole = _known(parts)
        if text is not None:
            read_already.update(inner)
            return text, None
        start = (start if start.endswith(".") or whole else start.rpartition(".")[0]).rstrip(".")
        return None, start if _DOTTED_OR_NAME.match(start) and target(start) else None

    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute):
            judge(node, *read(node), "attribute", isinstance(node.ctx, (ast.Store, ast.Del)))
        elif isinstance(node, ast.Call):
            kind = (node.func.id if isinstance(node.func, ast.Name)
                    else node.func.attr if isinstance(node.func, ast.Attribute) else None)
            texts = [spelled(item)[0] for item in node.args[:2]] if kind in {"patch", "setattr", "delattr", "object",
                                                                             "getattr"} else []
            if kind in {"patch", "setattr", "delattr"} and texts and texts[0] and _DOTTED.match(texts[0]):
                if target(texts[0]) and spells(texts[0]):
                    judge(node, texts[0], None, "spelled", True)  # mock.patch("pkg.mod.name"), monkeypatch.setattr("pkg.mod.name", ...)
            # hasattr, and getattr with a default, ask whether a name is there: a test that does goes on without it.
            elif (kind in {"setattr", "delattr", "object"} or kind == "getattr" and len(node.args) == 2) \
                    and len(texts) == 2 and texts[1] and texts[1].isidentifier():
                name, how = read(node.args[0], texts[1])
                # What a test sets on a class of its own is that class's, not the project's.
                if how != "derived" or kind == "getattr":
                    judge(node, name, how, "named", kind != "getattr")
            if kind in _NAME_CALLS and node.args:
                package = next((item.value for item in node.keywords if item.arg == "package"),
                               node.args[1] if len(node.args) > 1 else None) if kind in _RELATIVE_CALLS else None
                text, start = spelled(node.args[0], package)
                if package is not None and text and _DOTTED.match(text) and target(text) and spells(text):
                    judge(node, text, None, "spelled", False)  # importlib.import_module(".x", package=pkg.__name__)
                if loaded is not None and kind in _IMPORT_CALLS and text and _DOTTED_OR_NAME.match(text) \
                        and target(text) and spells(text):
                    loaded.add(text)
                # Not the method of that name of any other object: an HTTP client's patch(url).
                if unknown and bound and start and (kind in _IMPORT_CALLS or _patcher(node.func)):
                    note(start + "." + COMPUTED, "computed", node)
        elif isinstance(node, ast.Subscript) and isinstance(node.value, ast.Attribute) and node.value.attr == "modules" \
                and isinstance(node.value.value, ast.Name) and node.value.value.id == "sys":
            start = spelled(node.slice)[1] if unknown and bound else None
            if start:
                note(start + "." + COMPUTED, "computed", node)  # sys.modules[f"pkg.{name}"]
        elif isinstance(node, ast.Constant) and isinstance(node.value, str) and _DOTTED.match(node.value) \
                and id(node) not in data and target(node.value) and spells(node.value):
            judge(node, node.value, None, "spelled", False)
        if _composed(node) and id(node) not in read_already:
            text = spelled(node)[0]
            if text and id(node) not in data and _DOTTED.match(text) and target(text) and spells(text):
                judge(node, text, None, "spelled", False)
        if loaded is not None and isinstance(node, (ast.List, ast.Tuple, ast.Call)):
            items = node.args if isinstance(node, ast.Call) else node.elts
            # A command of a Python interpreter: python -m pkg.cli, python -c "from pkg import main". Not the
            # same flags of another program (git commit -m pkg).
            for position, (flag, item) in enumerate(zip(items, items[1:])):
                text = spelled(item)[0] if _is_text(flag) and flag.value in {"-m", "-c"} and any(
                    _interpreter(part) for part in items[:position]) else None
                if text and flag.value == "-m" and _DOTTED_OR_NAME.match(text) and target(text):
                    # What ``-m pkg`` runs of a package is its __main__ module.
                    module = text + ".__main__" if text + ".__main__" in bound else text
                    if spells(module):
                        loaded.add(module)
                elif text and flag.value == "-c":
                    loaded.update(name for name in uses(text, tops) or () if target(name))
    return found


def _patcher(function):
    """Whether what a call calls (patch, setattr, delattr) is the builtin of that name or a
    method of something that patches: mock.patch, mocker.patch, monkeypatch.setattr."""
    if isinstance(function, ast.Name):
        return True
    owner = function.value if isinstance(function, ast.Attribute) else None
    name = (owner.attr if isinstance(owner, ast.Attribute) else owner.id if isinstance(owner, ast.Name) else "").lower()
    return "mock" in name or "patch" in name


def _interpreter(node):
    """Whether an element of a command a test writes out is a Python interpreter: ``sys.executable``
    (a name or an attribute called executable, or one that says python), or a string that names
    one (python, python3.11, pypy3, also with a directory before it)."""
    name = node.attr if isinstance(node, ast.Attribute) else node.id if isinstance(node, ast.Name) else None
    if name is not None:
        return name == "executable" or "python" in name.lower()
    return _is_text(node) and bool(_PYTHON.fullmatch(PurePosixPath(node.value.replace("\\", "/")).name))


def _receiver(node):
    """The parameter in which a function that stands in a class body is given the object or the
    class it is called on: its first positional one. None for a static method, and for a
    function without one."""
    arguments = [*node.args.posonlyargs, *node.args.args]
    static = any((item.attr if isinstance(item, ast.Attribute) else getattr(item, "id", None)) == "staticmethod"
                 for item in getattr(node, "decorator_list", ()))
    return arguments[0].arg if arguments and not static else None


MAX_ALIAS_STEPS = 8  # test-side modules one name is followed through
_DOTTED_OR_NAME = re.compile(r"[A-Za-z_]\w*(?:\.[A-Za-z_]\w*)*\Z")


def test_side_aliases(path, tree, read, roots, unresolved=None, packages=None):
    """{name: the project name it stands for} for the names that the test file ``path`` (parsed:
    ``tree``) imports from a test-side module which binds them to names of the project. tomli:
    its tests' ``__init__.py`` says ``import tomli as tomllib`` and every test ``from . import
    tomllib``, so that ``tomllib._parser`` in a test is ``tomli._parser``, which a reading of
    the test's own imports does not show.

    ``read(name)`` gives the text of a test-side file of the repository, or None. A name is
    followed through relative imports and through absolute ones that a file beside or above the
    importing one answers (the nearest, as Python finds it), from module to module
    (MAX_ALIAS_STEPS), where each binds it by an import or by assigning another name of its
    top level, or to the module that importorskip or import_module is given by name.
    ``roots`` are the project's top-level module names. A name a module binds by a definition
    or a literal is the tests' own and no alias. ``unresolved``, a set when given, takes
    ``file: name`` for a name whose module is found and does not show what it is (the result
    of a call, a name the module gets by a star import, a name bound to two names of the
    project): what a test reads off such a name is not seen, and a reviewer has to look.

    ``packages(file)``, where given, is the package a file's relative imports start from
    (package_of): a relative import that no test-side file answers is then the project's name
    it stands for (``from ..core import parse`` in pkg/tests/__init__.py binds ``pkg.core.parse``)."""
    def files(base, parts):
        stem = "/".join(([] if base == "." else [base]) + parts)
        return [name for name in (stem + ".py", stem + "/__init__.py") if read(name) is not None]

    def located(importer, level, module):
        """The test-side file the import ``from <level dots><module> import ...`` in ``importer`` names."""
        above = [parent.as_posix() for parent in Path(importer).parents]
        for base in (above[level - 1:level] if level else above):
            found = files(base, module) if module else [name for name in [
                ("" if base == "." else base + "/") + "__init__.py"] if read(name) is not None]
            if found:
                return found[0]
        return None

    def binding(file, name, steps):
        """The project name ``name`` stands for at the top level of ``file``; None when it is the
        tests' own or cannot be told (then noted in ``unresolved``)."""
        try:
            module = ast.parse(read(file))
        except (SyntaxError, ValueError, RecursionError, MemoryError, TypeError):
            return None
        found, opaque, star = [], False, False
        for node in _statements(module.body):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (alias.asname or alias.name.split(".")[0]) == name:
                        whole = alias.name if alias.asname else alias.name.split(".")[0]
                        found.append(whole if whole.split(".")[0] in roots else None)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if alias.name == "*":
                        star = star or bool(node.level) or (node.module or "").split(".")[0] in roots
                    elif (alias.asname or alias.name) == name:
                        found.append(imported(file, node, alias, steps))
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.name == name:
                found.append(None)
            elif isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == name
                                                      for target in node.targets):
                value, chain = node.value, []
                while isinstance(value, ast.Attribute):
                    chain.append(value.attr)
                    value = value.value
                text = value.args[0].value if isinstance(value, ast.Call) and value.args and isinstance(
                    value.args[0], ast.Constant) and isinstance(value.args[0].value, str) else None
                if isinstance(value, ast.Name) and value.id != name and steps:
                    base = binding(file, value.id, steps - 1)
                    found.append(".".join([base, *reversed(chain)]) if base else None)
                elif text and not chain and (value.func.attr if isinstance(value.func, ast.Attribute) else getattr(
                        value.func, "id", "")) in {"importorskip", "import_module", "__import__"} and _DOTTED_OR_NAME.match(text):
                    # name = pytest.importorskip("pkg.mod"): the module of that name, where it is the project's
                    found.append(text if text.split(".")[0] in roots else None)
                else:
                    found.append(None)
                    opaque = opaque or isinstance(value, ast.Call)  # what a call returns is not read
        resolved = {item for item in found if item}
        if len(resolved) == 1:  # with a fallback beside it (try: import tomllib / except: import tomli as tomllib)
            return resolved.pop()
        if unresolved is not None and (resolved or opaque or not found and star):
            unresolved.add(file + ": " + name)
        return None

    def imported(importer, node, alias, steps):
        """What ``alias`` of the import statement ``node`` in ``importer`` stands for, or None."""
        module = (node.module or "").split(".") if node.module else []
        if not node.level and module and module[0] in roots:
            return node.module + "." + alias.name  # the project's own name
        if not steps:
            return None
        source = located(importer, node.level, module + [alias.name])
        if source is not None:
            return None  # a test-side module itself: its names are the tests' own
        source = located(importer, node.level, module)
        if source is not None:
            return binding(source, alias.name, steps - 1)
        # No test-side file answers a relative import: a module of the project may, from its package.
        base = _relative(packages(importer), node.level, node.module) if node.level and packages else None
        return base + "." + alias.name if base and base.split(".")[0] in roots else None

    found = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and not ((node.module or "").split(".")[0] in roots and not node.level):
            for alias in node.names:
                if alias.name != "*":
                    target = imported(path, node, alias, MAX_ALIAS_STEPS)
                    if target:
                        found[alias.asname or alias.name] = target
    return found


def test_modules(files, inventory, imported=()):
    """The dotted names of the test-side Python modules among ``files`` (every file of the
    repository): those that are no production source (``inventory``), named as module_name names
    them. A name under one of them is the tests' own, also where it starts like the project
    (a package's tests/_helpers.py)."""
    files = set(files)
    return {name for name in (module_name(path, files, imported) for path in files
                              if path.endswith(".py") and path not in inventory) if name}


_SHARED_FILES = frozenset({"conftest.py", "__init__.py"})


def _reached(files, tests, links=None, shared=None):
    """A check's own test files (``files``) and the test files they bring with them, of the readable
    test-side sources ``tests``, in two kinds.

    The check's own: its files and the test modules they import (relative imports, and absolute
    ones found from a directory above the importing file or from the repository's root: the
    nearest file of that name, never a namesake further up), followed in turn: a module a test
    file imports is one its check chose to use. Only import statements are followed: a module
    named in a string (pytest_plugins, -p, importlib) is not read.

    Shared with every test beside them, and put into ``shared`` when a set is given: every
    conftest.py and package __init__.py above one of the check's own files (pytest runs both before
    the file), those among ``files``, and what these import in turn, unless the check's own files
    import it themselves. A conftest.py is always shared, also one a test file imports by name,
    and so is a package's __init__.py above an own file, also where a test imports the package.

    The own files come first, all of them; at most MAX_HELPERS more are added, and what lies beyond
    that is not read. ``links`` remembers what each file brings, for a caller that asks about many
    checks."""
    links = {} if links is None else links

    def brings(name):
        """(the test modules ``name`` imports, the conftest.py and __init__.py files above it)."""
        if name not in links:
            above = [parent.as_posix() for parent in Path(name).parents]
            beside = {("" if parent == "." else parent + "/") + common for parent in above for common in _SHARED_FILES}
            imported = set()
            try:
                nodes = list(ast.walk(ast.parse(tests[name])))
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                nodes = []
            for node in nodes:
                if isinstance(node, ast.Import):
                    modules, bases = [alias.name.split(".") for alias in node.names], above
                elif isinstance(node, ast.ImportFrom):
                    module = node.module.split(".") if node.module else []
                    modules = [module] + [module + [alias.name] for alias in node.names if alias.name != "*"]
                    # A relative import starts at the importing file's package, one directory up for each further dot.
                    bases = above[node.level - 1:node.level] if node.level else above
                else:
                    continue
                for parts in modules:
                    for base in bases if parts else ():  # the nearest directory first: the one Python finds
                        stem = "/".join(([] if base == "." else [base]) + parts)
                        here = [item for item in (stem + ".py", stem + "/__init__.py") if item in tests]
                        if here:
                            imported.update(here)
                            break
            links[name] = (sorted(item for item in imported if item != name),
                           sorted(item for item in beside if item in tests and item != name))
        return links[name]

    named = [name for name in dict.fromkeys(files) if name in tests]
    own = [name for name in named if PurePosixPath(name).name not in _SHARED_FILES]
    seen, pending, given = set(own), deque(own), set(named)

    def add(item, found):
        if item not in seen and (item in given or len(seen | given) - len(given) < MAX_HELPERS):
            seen.add(item)
            found.append(item)
            pending.append(item)

    while pending:
        for item in brings(pending.popleft())[0]:
            if PurePosixPath(item).name != "conftest.py":
                add(item, own)
    def holds(package, name):
        """Whether the package of the __init__.py ``package`` holds the file ``name``."""
        directory = PurePosixPath(package).parent.as_posix()
        return name != package and (directory == "." or name.startswith(directory + "/"))

    packages = [name for name in own if PurePosixPath(name).name == "__init__.py" and any(holds(name, other) for other in own)]
    own = [name for name in own if name not in packages]
    common = list(packages)
    for item in [name for name in named if name not in seen] + [item for name in own for item in brings(name)[1]]:
        add(item, common)
    while pending:
        imported, beside = brings(pending.popleft())
        for item in imported + beside:
            add(item, common)
    if shared is not None:
        shared.update(common)
    return own + common


SOURCE_ROOTS = ("src", "lib", "python")  # a leading directory of these names holds the modules, and is no part of theirs


def imported_modules(sources):
    """Every module name the Python ``sources`` (texts) import absolutely, with its leading parts:
    how a project's own files and tests spell its modules."""
    found = set()
    for text in sources:
        try:
            tree = ast.parse(text)
        except (SyntaxError, ValueError, RecursionError, MemoryError):
            continue
        for node in ast.walk(tree):
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and not node.level and node.module else [])
            for name in names:
                parts = name.split(".")
                found.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
    return found


def module_name(path, files, imported=()):
    """The dotted module a Python file of ``files`` is imported as, as far as its place tells.

    From its first directory that is a package (it holds an __init__.py) on, every directory is
    part of the name, also one without an __init__.py (a namespace package inside a package). The
    directories before it are left out (a source root, a scripts directory, a project folder),
    unless ``imported`` (imported_modules of the project's files) shows that the project itself
    imports the package under them: then they are namespace packages and part of the name. A
    file under no package keeps its directories, without a leading source root (SOURCE_ROOTS).
    None for a path that spells no module. Packaging that maps names elsewhere (package_dir) is
    not read."""
    parts = path[:-3].split("/")
    directories = parts[:-1]
    first = next((index for index in range(len(directories))
                  if "/".join(directories[:index + 1]) + "/__init__.py" in files), None)
    if first is not None:
        # The longest name under which the project imports the package: with the directories before
        # it as namespace packages (all of them, or without a source root), else from the package on.
        # A name like pkg.pkg is no such evidence where the directory before the package is named like
        # the package and the package itself holds a module of that name (a project folder named like
        # its package): the import is that module's.
        package = "/".join(directories[:first + 1])

        def namespace(index):
            inner = package + "/" + "/".join(directories[index + 1:first + 1])
            explained = directories[index] == directories[first] and (
                inner + ".py" in files or inner + "/__init__.py" in files)
            return ".".join(directories[index:first + 1]) in imported and not explained
        start = next((index for index in range(first) if namespace(index)), first)
        parts = parts[start:]
    elif len(parts) > 1 and parts[0] in SOURCE_ROOTS and parts[0] + "/__init__.py" not in files:
        parts = parts[1:]
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts) if parts and all(part.isidentifier() for part in parts) else None


def package_of(path, files, imported=()):
    """The dotted package that the relative imports of the Python file ``path`` start from: the
    package its module lies in (module_name, with ``files`` and ``imported`` as it takes them), or
    the package itself for its __init__.py. None for a file whose directory holds no __init__.py:
    Python and pytest import such a file under no package, and refuse its relative imports."""
    directory = PurePosixPath(path).parent
    if (directory / "__init__.py").as_posix().removeprefix("./") not in files:
        return None
    name = module_name(path, files, imported)
    if name is None:
        return None
    return name if PurePosixPath(path).name == "__init__.py" else name.rpartition(".")[0] or None


def _relative(package, level, module):
    """The dotted module that ``from <level dots><module> import ...`` names in a file of the package
    ``package`` (package_of): None where the dots climb above its top package, and where no
    package is known."""
    parts = package.split(".") if package else []
    if not parts or level - 1 >= len(parts):
        return None
    return ".".join([*parts[:len(parts) - (level - 1)], *([module] if module else [])])


def module_names(root, files, imported=(), sources=None):
    """{dotted module: the names it binds at its top level} for the Python files ``files`` under
    ``root`` (definitions, assignments and imports; statements under if, try and with included): what
    a dotted string has to spell to be a use of the project. Modules are named as module_name names
    them, with ``imported`` (dotted names the project is known under, such as the leading parts of
    its contract's names) and what these files import themselves as the evidence for namespace
    packages. A file that cannot be read or parsed binds nothing here. ``sources``, a dict when
    given, takes {dotted module: (its parsed source, whether it is a package's __init__.py)} for
    the modules that parse: what class_members reads."""
    from pathlib import Path

    trees = {}
    for path in sorted(files):
        if path.endswith(".py"):
            try:
                target = Path(root) / path
                trees[path] = ast.parse(target.read_text(encoding="utf-8", errors="replace")) \
                    if target.stat().st_size <= MAX_SOURCE else None
            except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
                trees[path] = None
    seen = set(imported)
    for tree in trees.values():
        for node in ast.walk(tree) if tree is not None else ():
            names = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and not node.level and node.module else [])
            for name in names:
                parts = name.split(".")
                seen.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
    found = {}
    for path, tree in trees.items():
        dotted = module_name(path, files, seen)
        if not dotted or dotted in found:
            continue
        names = set()
        for node in _statements(tree.body) if tree is not None else ():
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.add(node.name)
            elif isinstance(node, (ast.Import, ast.ImportFrom)):
                names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                names.update(inner.id for inner in ast.walk(node) if isinstance(inner, ast.Name)
                             and isinstance(inner.ctx, ast.Store))
        found[dotted] = names
        if sources is not None and tree is not None:
            sources[dotted] = (tree, path.endswith("/__init__.py") or path == "__init__.py")
    return found


def definitions(root, files, names, imported=()):
    """Where the source defines the dotted ``names`` (a contract's): {name: (file, the name's parts in
    that file, its kind)} for the names that the Python files ``files`` under ``root`` define as
    a function or a class, as far as a reading of the source tells. Nothing is run.

    A name is read as a module of the project (the longest leading part that is one, named as
    module_names names it, with ``imported`` as its evidence for namespace packages) and what
    follows inside it: a function or a class of the module, a method of the class, a class in
    the class. Where the module only passes the name on, the name is followed to the module
    that defines it: ``from .core import read``, an import under another name, a star import
    (``pkg.read`` is then ``("pkg/core.py", ("read",), "function")``, and ``pkg.Reader.load``
    ``("pkg/core.py", ("Reader", "load"), "function")``). The kind is ``function`` (a method
    included, and one under a decorator: a property) or ``class``. The parts are the
    statement's own names, whatever the contract calls it.

    Left out, since nothing here says where its code is: a name that is a module, a constant,
    a name bound by an assignment (an alias, a class made by a call), one that comes from
    outside the project, a member that the class does not define in its own body (an inherited
    one), and a name no reading resolves."""
    from pathlib import Path

    files, trees = set(files), {}
    for path in sorted(files):
        if path.endswith(".py"):
            try:
                target = Path(root) / path
                trees[path] = ast.parse(target.read_text(encoding="utf-8", errors="replace")) \
                    if target.stat().st_size <= MAX_SOURCE else None
            except (OSError, SyntaxError, ValueError, RecursionError, MemoryError):
                trees[path] = None
    seen = set(imported)
    for tree in trees.values():  # what these files import themselves, as module_names takes it
        for node in ast.walk(tree) if tree is not None else ():
            found = ([alias.name for alias in node.names] if isinstance(node, ast.Import) else
                     [node.module] if isinstance(node, ast.ImportFrom) and not node.level and node.module else [])
            for name in found:
                parts = name.split(".")
                seen.update(".".join(parts[:end]) for end in range(1, len(parts) + 1))
    modules = {}
    for path, tree in trees.items():
        dotted = module_name(path, files, seen)
        if dotted and dotted not in modules and tree is not None:
            modules[dotted] = _Module(dotted, path, tree, path.endswith("/__init__.py") or path == "__init__.py")
    steps = [0]

    def find(module, name, following=frozenset()):
        """The module that defines ``name`` of the project module ``module`` and its statement there."""
        steps[0] += 1
        if steps[0] > MAX_STEPS or (module, name) in following or module not in modules:
            return None  # too long a search, a circular re-export, a module from outside
        found, following = modules[module], following | {(module, name)}
        if found.defined.get(name) is not None:
            return found, found.defined[name]
        if name in found.bound:
            base, original = found.bound[name]
            return find(base, original, following) if original is not None and base != module else None
        if name in found.defined:
            return None  # bound by an assignment
        for star in found.stars:
            target = modules.get(star)
            if target is not None and _public(name) and (
                    target.exported is None or not target.readable or name in target.exported):
                result = find(star, name, following)
                if result is not None:
                    return result
        return None

    def member(node, name):
        """The function or class named ``name`` that the class ``node`` defines in its own body."""
        return next((item for item in _statements(node.body) if isinstance(
            item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and item.name == name), None)

    found = {}
    for name in names:
        parts = name.split(".")
        end = next((end for end in range(len(parts) - 1, 0, -1) if ".".join(parts[:end]) in modules), None)
        result = find(".".join(parts[:end]), parts[end]) if end is not None else None
        if result is None:
            continue
        holder, node = result
        inside = [node.name]
        for part in parts[end + 1:]:
            node = member(node, part) if isinstance(node, ast.ClassDef) else None
            if node is None:
                break
            inside.append(node.name)
        if node is not None:
            found[name] = (holder.path, tuple(inside), "class" if isinstance(node, ast.ClassDef) else "function")
    return found


def _class_binds(node):
    """The attributes a class statement binds itself: what the statements of its body bind, what
    its methods assign to their first parameter (``self.name = ...``) or set on it by name
    (``setattr(self, "name", ...)``), and the names its ``__slots__`` lists."""
    names = set(_bound(node.body))
    for item in _statements(node.body):
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(item.name)
        elif isinstance(item, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in item.names)
        elif isinstance(item, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "__slots__"
                                                  for target in item.targets):
            names.update(_literal_names(item.value) or ())
        if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)):
            first = [*item.args.posonlyargs, *item.args.args][:1]
            for inner in ast.walk(item) if first else ():
                if isinstance(inner, ast.Attribute) and isinstance(inner.ctx, (ast.Store, ast.Del)) \
                        and isinstance(inner.value, ast.Name) and inner.value.id == first[0].arg:
                    names.add(inner.attr)
                elif isinstance(inner, ast.Call) and isinstance(inner.func, ast.Name) and inner.func.id == "setattr" \
                        and len(inner.args) > 1 and isinstance(inner.args[0], ast.Name) and inner.args[0].id == first[0].arg \
                        and _is_text(inner.args[1]):
                    names.add(inner.args[1].value)
    return names


def class_members(sources):
    """A lookup of what the classes of a project bind, over its parsed modules ``sources`` ({dotted
    module: (parsed source, whether it is a package)}, as module_names fills it).

    ``members(name)`` gives the attributes that the class under the dotted name ``name`` binds
    (_class_binds), with those of its bases that are classes of the project; None where the
    name leads to no class statement this reading finds. A name is followed as a test may spell
    it: through the imports and the assignments by which a module passes a class on (``from
    ._base import Bimap`` in the package's __init__.py), as far as MAX_ALIAS_STEPS of them. A
    base is followed as its module writes it: a plain name, or a dotted one whose leading parts
    name a module of the project there (``class Target(base.Base)`` after ``from . import
    base``, ``import pkg.base``, ``import pkg.base as b``), with its type parameters or without
    (``class bidict(MutableBidict[KT, VT])``). A public name that a module takes from another
    with a star import is followed into that module. A base that is anything else (a call), or
    that leads outside the project, adds nothing.

    The answer says what the project's source certainly binds, not all that an object has: what
    a class gets from a base outside the project (unittest.TestCase), from a metaclass, a
    decorator or code that sets attributes by a computed name is not in it. A reading that asks
    whether a private attribute a test reads is the project's takes only a name that is."""
    answers = {}
    # Every leading part of a module's name: the project's packages, also one without a file of its own.
    packages = {name.rsplit(".", count)[0] for name in sources for count in range(1, name.count(".") + 1)}

    def named(module, node):
        """The dotted module that the import statement ``node`` of the module ``module`` names, or None."""
        if not node.level:
            return node.module
        parts = (module if sources[module][1] else module.rpartition(".")[0]).split(".")
        if node.level - 1 >= len(parts) or parts == [""]:
            return None
        return ".".join([*parts[:len(parts) - node.level + 1], *([node.module] if node.module else [])])

    def definition(module, name, steps):
        """``(module, class statement)`` that the top-level name ``name`` of ``module`` stands for, or None."""
        if module not in sources or steps <= 0:
            return None
        for node in _statements(sources[module][0].body):
            found = None
            if isinstance(node, ast.ClassDef) and node.name == name:
                return module, node
            if isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (alias.asname or alias.name) == name and alias.name != "*" and named(module, node):
                        found = found or definition(named(module, node), alias.name, steps - 1)
                    elif alias.name == "*" and _public(name) and named(module, node):
                        found = found or definition(named(module, node), name, steps - 1)
            elif isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id == name for target in node.targets):
                found = written(module, node.value, steps - 1)
            if found:
                return found
        return None

    def module_at(module, name, steps):
        """The module of the project that the top-level name ``name`` of ``module`` stands for:
        what an import binds it to there (``import pkg``, ``import pkg.base as name``, ``from pkg
        import name``, ``from . import base as name``; a name that the package so named passes
        on is followed in turn), else the package's own module of that name where nothing in
        its __init__.py binds the name (a package without a file binds nothing). None where it
        is no module this reading finds: one outside the project, a name bound another way."""
        if steps <= 0 or module not in sources and module not in packages:
            return None
        other = False
        for node in _statements(sources[module][0].body) if module in sources else ():
            found = None
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if (alias.asname or alias.name.split(".")[0]) == name:
                        found, other = alias.name if alias.asname else name, True
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    if (alias.asname or alias.name) == name and alias.name != "*":
                        base, other = named(module, node), True
                        found = base + "." + alias.name if base else None
                        if found not in sources and found not in packages:
                            found = module_at(base, alias.name, steps - 1)
            elif isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                other = other or node.name == name
            else:
                other = other or name in _bound([node])
            if found in sources or found in packages:
                return found
        found = module + "." + name
        return found if (module not in sources or sources[module][1]) and not other and (
            found in sources or found in packages) else None

    def written(module, node, steps):
        """``(module, class statement)`` that the expression ``node`` of ``module`` names: a plain
        name, or a dotted one whose parts before the last lead from module to module of the
        project (``base.Base``, ``pkg.sub.base.Base``), either with type parameters behind it
        (``Base[K, V]``: the class Base). None for anything else."""
        node = node.value if isinstance(node, ast.Subscript) else node
        parts = []
        while isinstance(node, ast.Attribute):
            parts.append(node.attr)
            node = node.value
        if not isinstance(node, ast.Name):
            return None
        for part in (node.id, *reversed(parts[1:])) if parts else ():
            module = module_at(module, part, steps)
            if module is None:
                return None
        return definition(module, parts[0] if parts else node.id, steps)

    def bound_by(module, node, seen):
        if id(node) in seen:
            return set()
        seen.add(id(node))
        names = _class_binds(node)
        for base in node.bases:
            found = written(module, base, MAX_ALIAS_STEPS)
            names |= bound_by(*found, seen) if found else set()
        return names

    def members(name):
        if name not in answers:
            parts = name.split(".")
            module = next((".".join(parts[:end]) for end in range(len(parts) - 1, 0, -1)
                           if ".".join(parts[:end]) in sources), None)
            found = definition(module, parts[-1], MAX_ALIAS_STEPS) \
                if module is not None and len(parts) == module.count(".") + 2 else None
            answers[name] = frozenset(bound_by(*found, set())) if found else None
        return answers[name]
    return members


def roots(files, every=None, imported=()):
    """The top-level module names of the Python files ``files``; ``every`` (default: the same files)
    holds the files that make a directory a package."""
    found = {module_name(path, files if every is None else every, imported) for path in files if path.endswith(".py")}
    return {name.split(".")[0] for name in found if name}


def _public(name):
    """Whether a name is one a user may rely on: no leading underscore, or a name like __version__
    (not one every module has, INHERENT)."""
    return not name.startswith("_") or (name.startswith("__") and name.endswith("__") and name not in INHERENT)


def _literal_names(node):
    try:
        value = ast.literal_eval(node)
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None
    return list(value) if isinstance(value, (list, tuple)) and all(isinstance(item, str) for item in value) else None


def _statements(body):
    """The statements of a module, with those under its if, try and with blocks: what may bind a name
    at its top level."""
    for node in body:
        yield node
        for field in ("body", "orelse", "finalbody"):
            if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                yield from _statements(getattr(node, field, None) or [])
        for handler in getattr(node, "handlers", None) or []:
            yield from _statements(handler.body)


class _Module:
    """What one module file shows without running it."""

    def __init__(self, name, path, tree, package):
        self.name, self.path, self.package = name, path, package
        self.defined, self.bound, self.exported, self.readable = {}, {}, None, True
        self.program = any(isinstance(node, ast.If) and "__name__" in ast.dump(node.test) and "__main__" in ast.dump(node.test)
                           for node in tree.body)
        self.options = sorted({argument.value for call in ast.walk(tree) if isinstance(call, ast.Call)
                               and getattr(call.func, "attr", None) == "add_argument"
                               for argument in call.args if isinstance(argument, ast.Constant)
                               and isinstance(argument.value, str) and argument.value.startswith("-")})
        self.stars = []
        # Names the text binds and the imported module does not have: an annotation without a value, a name a
        # later ``del`` removes, and what stands under ``if TYPE_CHECKING:`` (for a reader that lists what a
        # module defines: propose's proposal without evidence).
        self.unbound = set()
        for node in tree.body:
            if isinstance(node, ast.If) and "TYPE_CHECKING" in ast.dump(node.test):
                for inner in _statements(node.body):
                    if isinstance(inner, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                        self.unbound.add(inner.name)
                    elif isinstance(inner, (ast.Assign, ast.AnnAssign)):
                        self.unbound.update(target.id for target in (inner.targets if isinstance(inner, ast.Assign)
                                                                     else [inner.target]) if isinstance(target, ast.Name))
        for node in _statements(tree.body):
            if isinstance(node, ast.AnnAssign) and node.value is None and isinstance(node.target, ast.Name):
                self.unbound.add(node.target.id)
            elif isinstance(node, ast.Delete):
                self.unbound.update(target.id for target in node.targets if isinstance(target, ast.Name))
        for node in _statements(tree.body):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                self.defined.setdefault(node.name, node)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.asname or "." not in alias.name:
                        self.bound.setdefault(alias.asname or alias.name, (alias.name, None))
            elif isinstance(node, ast.ImportFrom):
                base = self._absolute(node)
                for alias in node.names:
                    if base and alias.name == "*":
                        self.stars.append(base)
                    elif base:
                        self.bound.setdefault(alias.asname or alias.name, (base, alias.name))
            elif isinstance(node, (ast.Assign, ast.AnnAssign, ast.AugAssign)):
                targets = node.targets if isinstance(node, ast.Assign) else [node.target]
                for target in targets:
                    if isinstance(target, ast.Name) and target.id == "__all__":
                        listed = _literal_names(node.value) if node.value is not None else None
                        if listed is None:
                            self.readable = False
                        else:
                            self.exported = [*(self.exported or []), *listed]
                    elif isinstance(target, ast.Name) and not isinstance(node, ast.AugAssign):
                        self.defined.setdefault(target.id, None)

    def _absolute(self, node):
        if not node.level:
            return node.module
        parts, up = (self.name.split(".") if self.package else self.name.split(".")[:-1]), node.level - 1
        if up > len(parts):
            return None
        return ".".join([*parts[:len(parts) - up], *([node.module] if node.module else [])]) or None


def _signature(node):
    text = ast.unparse(node.args)
    return "(" + text + ")" + (" -> " + ast.unparse(node.returns) if node.returns is not None else "")


def _entries(dotted, node):
    """The interface entries of one public name whose definition is ``node`` (None: no definition read)."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        return [["Public callable " + dotted + _signature(node), "Public name " + dotted]]
    if not isinstance(node, ast.ClassDef):
        return [["Public name " + dotted]]
    bases = ", ".join(ast.unparse(base) for base in node.bases)
    found, seen = [["Public class " + dotted + (" (bases: " + bases + ")" if bases else ""), "Public class " + dotted]], set()
    for item in node.body:
        if not isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef)) or item.name in seen:
            continue
        if not (_public(item.name) or item.name in {"__init__", "__call__"}) or len(seen) >= MAX_METHODS:
            continue
        seen.add(item.name)
        decorators = {ast.unparse(decorator).split(".")[-1].split("(")[0] for decorator in item.decorator_list}
        if decorators & {"setter", "deleter"}:
            continue
        name = dotted + "." + item.name
        found.append(["Public name " + name] if decorators & {"property", "cached_property"}
                     else ["Public callable " + name + _signature(item), "Public name " + name])
    return found


def _within_bounds(proposed, total=MAX_TOTAL_ENTRIES):
    """{capability: how many of its proposed entries a manifest keeps}, from the first on: at most
    MAX_ENTRIES and MAX_INTERFACE_TEXT characters each, and ``total`` together (MAX_TOTAL_ENTRIES
    unless the caller has less room). Where the
    total is over, every capability keeps up to the same number, the largest that fits: the
    largest capabilities give way first, and a small one keeps all it has."""
    kept = {}
    for key, entries in proposed.items():
        count = text = 0
        for entry in entries[:MAX_ENTRIES]:
            text += len(entry)
            if text > MAX_INTERFACE_TEXT:
                break
            count += 1
        kept[key] = count
    if sum(kept.values()) > total:
        low, high = 0, max(kept.values())
        while low < high:
            level = (low + high + 1) // 2
            low, high = (level, high) if sum(min(count, level) for count in kept.values()) <= total \
                else (low, level - 1)
        kept = {key: min(count, low) for key, count in kept.items()}
    return kept


def _sources(root, names):
    """name -> text of the Python files ``names`` under ``root`` that can be read (bounded)."""
    found = {}
    for name in sorted(names):
        if not name.endswith(".py"):
            continue
        try:
            target = root / name
            if target.stat().st_size <= MAX_SOURCE:
                found[name] = target.read_text(encoding="utf-8", errors="replace")
        except OSError:
            continue
    return found


def propose(path, manifest):
    """Each capability's proposed interface, read from the project's Python source without running it.

    A public name of a public module is proposed when the module, or the package that re-exports
    it, lists it in ``__all__`` (a computed ``__all__`` is read as the idiom it almost always is:
    every public name the module defines or imports from the project); for a module without
    ``__all__``, when a Python file outside the production source (a test, an example, a script)
    uses it, or a test module that a check runs by name (rewrite.run_test_modules: production
    source by its name, and a test all the same). Names of a private module (a part
    of its dotted name starts with an underscore) are proposed only where a public one re-exports
    them. A name that a check of the manifest uses in the code of its own command (``python -c
    "..."``: a check its owner wrote into the manifest) is proposed as well, whatever ``__all__``
    says and private or not: the check states what has to hold, so it is never left out for it. Re-exports are followed, star imports included; a name that is a module of
    the project is no entry (its own names are proposed where it exports them). A class comes with its public
    methods, a program (a file with a ``__main__`` block) with the options it adds. An entry goes
    to the capability that owns the file defining the name (the deepest one that does). Returns
    ``{"capabilities": {id: [entries]}, "internal": [ids without entries], "modules": n,
    "unreadable_modules": [...], "unresolved_exports": [names listed or used that nothing the
    reading follows binds], "dropped_entries": n, "truncated": {id: n}, "roots": [top-level
    module names], "owners": {dotted module: the capability that owns its file},
    "without_evidence": {...}}``. What a project's users rely on beyond Python names (settings, registered
    names, file formats, messages) no static reading finds: the reviewer adds those entries.

    For TypeScript and JavaScript source the entries are those of es_contract.evidence, written as
    ``Export name of path`` (es_entry): an export that a test, an example or a script takes from a source
    file, and the exports of the package.json's entry points, each for the capability that owns the
    definition (``es_modules``: what was read). There is no proposal without evidence for such a project.

    ``without_evidence`` is a proposal of another kind, kept apart from the entries above so that
    nobody takes it for them. A top-level package (or module) of which nothing shows a public
    surface gets none of the entries above, so every capability of it is internal, and a
    repository without tests is usually such a package: none of the routes above gave one of
    its names an entry (an ``__all__`` that is empty or lists submodules, and a check that only
    imports a module, give none), and its owner declared no contract for a capability that owns
    a file of it. For such a package, and for no other, the names its public modules define
    themselves are listed (a module is public when no part of its dotted name starts with an
    underscore and its file is a module users import: source by the snapshot's kind, in a
    package or a module by itself, so no test module, setup.py, docs/conf.py, example or
    script; a name when it does not start with an underscore, no import binds it anywhere in
    the module, the imported module has it (not one under ``if TYPE_CHECKING``, a bare
    annotation or one a ``del`` removes) and an ``__all__`` of the module, where it declares
    one, lists it), each with the entries a name found by
    evidence would have, and a ``__main__`` module as a program of its own. They go to the
    capability that owns the module's file, and only to one that has no entry by evidence (one
    with a program entry keeps that as its contract): ``{"packages": [the packages], "capabilities":
    {id: [entries]}, "entries": how many are listed, "left_out": how many were not for want of
    room (MAX_PROPOSED_ENTRIES in all, shared as the entries above are, and no more than a
    manifest still has room for), "truncated": {id: n}}``. Helper functions may be among them:
    nothing says that any of these names is relied on. Empty where every package shows something.
    """
    from pathlib import Path

    from .capabilities import _normalize_manifest, _source_inventory
    from .knowledge import _text
    from .repository import collect_snapshot
    from .rewrite import run_test_modules

    # The lists are judged before anything is read from them: what follows reads objects alone and
    # would pass over an entry that is none, which planning refuses and convert reads as it stands.
    if not isinstance(manifest, dict):
        raise ValueError("A manifest with capabilities is needed")
    for key, label in (("capabilities", "capability"), ("checks", "check")):
        if not isinstance(manifest.get(key, []), list):
            raise ValueError("A manifest's " + key + " must be a list")
        if any(not isinstance(item, dict) for item in manifest.get(key, [])):
            raise ValueError("Each " + label + " must be an object")
    snapshot = collect_snapshot(path)
    root, inventory = Path(snapshot["root"]), _source_inventory(snapshot)
    plain = {key: value for key, value in manifest.items() if key != "knowledge"}
    plain["capabilities"] = [{key: value for key, value in node.items() if key not in {"surface", "interface"}}
                             for node in manifest.get("capabilities", [])]
    plain["checks"] = [{key: value for key, value in check.items() if key != "knowledge_ids"}
                       for check in manifest.get("checks", [])]
    normalized, files, depths = _normalize_manifest(plain, root, inventory, True)
    owner = {}
    for position, node in enumerate(normalized["capabilities"]):
        for name in files[node["id"]]:
            if name not in owner or (depths[node["id"]], -position) > owner[name][0]:
                owner[name] = ((depths[node["id"]], -position), node["id"])
    owner = {name: found[1] for name, found in owner.items()}
    every = set(snapshot["files"])
    # Of each capability's own production source: whether any is of an ecosystem read here, and its suffixes.
    owned = {}
    for name, capability in owner.items():
        if name in inventory and ecosystems.found_in([name]):
            owned.setdefault(capability, []).append(name)
    # In a project that holds Python source every capability is judged as it always was: a shell script, a C
    # kernel or a stylesheet beside Python is internal where nothing shows a user of it (the rule for
    # leaf_test_validity.nothing_to_knock_out has the same bound).
    from . import rust_contract
    rs = rust_contract.evidence(root, every, inventory, owner)
    rs_covered = set(rs["covered_files"])
    languages = {} if ecosystems.has_python(inventory) else {
        capability: (any(ecosystems.has_source(names, kind) for kind in EVIDENCE)
                     or any(name in rs_covered for name in names),
                     sorted({PurePosixPath(name).suffix.lower() for name in names
                             if ecosystems.of_path(name) not in EVIDENCE and name not in rs_covered}))
        for capability, names in owned.items()}
    texts = _sources(root, every)
    seen = imported_modules(texts.values())  # how the project's own files spell its modules

    modules, unreadable = {}, []
    for name in sorted(inventory):
        dotted = module_name(name, every, seen) if name.endswith(".py") else None
        if not dotted:
            continue
        try:
            tree = ast.parse(texts[name])
        except (KeyError, SyntaxError, ValueError, RecursionError, MemoryError):
            unreadable.append(name)
            continue
        if dotted not in modules:
            modules[dotted] = _Module(dotted, name, tree, name.endswith("/__init__.py"))
    top = {name.split(".")[0] for name in modules}
    imported = {}
    # Tests, examples, scripts: what users of the project use. A test module a check runs by name is one of
    # them, though it is production source by its name (rewrite.run_test_modules).
    run = set().union(*run_test_modules(root, plain["checks"], inventory, every))
    for name in sorted((every - set(inventory)) | run):
        for full in (uses(texts[name], top, package=package_of(name, every, seen)) if name in texts else None) or ():
            module, _, leaf = full.rpartition(".")
            if module in modules and leaf:
                imported.setdefault(module, set()).add(leaf)
    # A check whose code stands in its own command (python -c "...") was written into the manifest by its
    # owner: the public names it uses are relied on, whatever the module's __all__ says.
    # What such a check imports and no reading resolves (a module made when the project runs, an
    # attribute set from elsewhere) is in the contract of the capability the check is for, as a name.
    relied, asserted = {}, []
    for check in manifest.get("checks", []) if isinstance(manifest.get("checks"), list) else ():
        covers = [name for name in check.get("capabilities") or [] if isinstance(name, str)] if isinstance(check, dict) else []
        for text in inline_sources(check) if isinstance(check, dict) else ():
            for full in uses(text, top) or ():
                module, _, leaf = full.rpartition(".")
                if module in modules and leaf:
                    relied.setdefault(module, set()).add(leaf)
            for full in uses(text, top, attributes=False) or ():
                module, _, leaf = full.rpartition(".")
                if leaf and full not in modules and module not in modules and covers:
                    asserted.append((covers[0], full))

    def definition(module, name, depth=0):
        """What ``name`` of the project module ``module`` is: ("definition", its module, its node or
        None), ("module", None, None) for a module of the project, ("name", the module that binds
        it, None) for a name from outside the project; None when nothing the reading follows binds it."""
        key = (module, name)
        if key in resolved:
            return resolved[key]
        steps[0] += 1
        if steps[0] > MAX_STEPS:  # modules that star-import each other without end: give the search up
            return None
        if key in following:  # a circular re-export: this path finds nothing, another may
            cut[0] = True
            return None
        following.add(key)
        outer, cut[0] = cut[0], False
        result = follow(module, name, depth)
        following.discard(key)
        if result is not None or not cut[0]:  # an answer that a cut path could not have changed
            resolved[key] = result
        cut[0] = cut[0] or outer
        return result

    def follow(module, name, depth):
        found = modules[module]
        if depth > 16:
            return None
        if found.defined.get(name) is not None:
            return ("definition", found, found.defined[name])
        if name in found.bound:  # before a plain assignment: "except ImportError: name = None" is the fallback
            base, original = found.bound[name]
            if original is None:  # import base as name
                return ("module", None, None) if base in modules else ("name", found, None)
            if base not in modules:
                return ("name", found, None)
            if base == module:  # from . import name: a module of this package, or nothing
                return ("module", None, None) if module + "." + name in modules else None
            return definition(base, original, depth + 1)
        if name in found.defined:
            return ("definition", found, None)
        for star in found.stars:
            target = modules.get(star)
            if target is not None and _public(name) and (
                    target.exported is None or not target.readable or name in target.exported):
                result = definition(star, name, depth + 1)
                if result is not None:
                    return result
        # A package's module that nothing else binds under this name (import pkg.name makes it one).
        if module + "." + name in modules:
            return ("module", None, None)
        # Nothing in the project binds it, and the module star-imports from outside the project: the
        # name can only come from there, and the module passes it on.
        return ("name", found, None) if any(star not in modules for star in found.stars) else None

    proposed, dropped, unresolved = {node["id"]: [] for node in normalized["capabilities"]}, 0, []
    resolved, following, cut, steps = {}, set(), [False], [0]

    def add(capability, wordings, into=None):
        """The first of ``wordings`` that an entry can be, among the capability's entries (``into``:
        the lists it goes to, the proposal by evidence unless given); whether there was one."""
        nonlocal dropped
        target = proposed if into is None else into
        for wording in wordings:
            try:
                entry = _text(wording, "interface entry", MAX_ENTRY)
            except ValueError:
                continue
            if "\n" in entry:
                continue
            if entry not in target.setdefault(capability, []):
                target[capability].append(entry)
            return True
        dropped += into is None
        return False

    # The top-level packages of which something shows a public surface: one of whose names a route gave an
    # entry (an ``__all__``, a use from outside the production source, a check written into the manifest).
    # Not one for which a route only stirred: an empty ``__all__``, one that lists submodules, a check that
    # imports a module and takes no name from it yield no entry, and such a package shows nothing.
    shown = set()
    for dotted, module in modules.items():
        if module.program and module.path in owner:
            add(owner[module.path], ["Program " + module.path + (": command-line options " + ", ".join(module.options)
                                                                 if module.options else "")])
        # What a check written into the manifest uses is in the contract as it stands, private or not.
        forced = sorted(relied.get(dotted, ()))
        if not all(_public(part) for part in dotted.split(".")):
            public = []  # a private module: users reach its names where a public one re-exports them
        elif module.exported is not None and module.readable:
            public = [name for name in dict.fromkeys(module.exported) if _public(name)]
        elif not module.readable:
            # __all__ is computed (the idiom: every public name the module binds): what it defines, what
            # it imports from the project and what its star imports export, with what users are seen to use.
            starred = [name for star in module.stars if star in modules
                       for name in (modules[star].exported if modules[star].exported is not None and modules[star].readable
                                    else modules[star].defined)]
            mine = [name for name, (base, _) in module.bound.items() if base in modules or base.split(".")[0] in top]
            public = [name for name in dict.fromkeys([*module.defined, *mine, *starred, *sorted(imported.get(dotted, ()))])
                      if _public(name)]
        else:
            public = sorted(name for name in imported.get(dotted, ()) if _public(name))
        for name in dict.fromkeys([*public, *forced]):
            result = definition(dotted, name)
            if result is None and name in relied.get(dotted, ()) and module.path in owner:
                # Relied on, though nothing here binds it.
                if add(owner[module.path], [["Public name " + dotted + "." + name][0]]):
                    shown.add(dotted.split(".")[0])
                continue
            if result is None:
                unresolved.append(dotted + "." + name)
                continue
            kind, source, node = result
            capability = owner.get((source or module).path) or owner.get(module.path)
            if kind == "module" or capability is None:
                continue
            try:
                found = _entries(dotted + "." + name, node)
            except (ValueError, RecursionError):  # a definition no text can be written for
                found = [["Public name " + dotted + "." + name]]
            for wordings in found:
                if add(capability, wordings):
                    shown.add(dotted.split(".")[0])
    for capability, full in asserted:
        if capability in proposed and add(capability, ["Public name " + full]):
            shown.add(full.split(".")[0])
    # What an ES-module project's own files show its users to rely on: the exports its tests take and its
    # package.json names (es_contract.evidence), each for the capability that owns the definition.
    from . import es_contract
    es = es_contract.evidence(root, every, inventory, owner)
    for capability in sorted(es["entries"]):
        for entry in es["entries"][capability]:
            if capability in proposed:
                add(capability, [entry])
    for capability in sorted(rs["entries"]):
        for entry in rs["entries"][capability]:
            if capability in proposed:
                add(capability, [entry])
    # A capability that owns source no evidence is read of (in a project without Python): that source's
    # structure is its contract, in words, before whatever is read of it, so that no bound cuts it.
    unread = {key: found[1] for key, found in sorted(languages.items()) if found[1]}
    for key, suffixes in unread.items():
        if key in proposed:
            proposed[key].insert(0, STRUCTURE_STANDS % ", ".join(suffixes))
    kept = _within_bounds(proposed)
    truncated = {key: len(entries) - kept[key] for key, entries in proposed.items() if len(entries) > kept[key]}
    # An export of an ES module that does not fit a capability's list is not freed by the cut: the last entries
    # that fit give their place to one that says the rest stands as it is, and the report names what it stands for.
    truncated_names = {}
    for key in truncated:
        entries, room = proposed[key], kept[key]
        if room and any(ES_ENTRY.match(entry) for entry in entries[room:]):
            room -= 1
            while room and sum(map(len, entries[:room])) + len(CUT_STANDS) + 12 > MAX_INTERFACE_TEXT:
                room -= 1
            lost = entries[room:]
            proposed[key] = [*entries[:room], CUT_STANDS % len(lost)]
            kept[key], truncated[key] = room + 1, len(lost)
            truncated_names[key] = [found.group(2) + ":" + found.group(1) for found in map(ES_ENTRY.match, lost) if found][:MAX_CUT_NAMED]
    # And a package for a capability of which its owner declared a contract: the owner has spoken for it.
    stated = {node.get("id") for node in manifest.get("capabilities", [])
              if node.get("surface") == "external" or node.get("interface")}
    shown |= {dotted.split(".")[0] for dotted, module in modules.items() if owner.get(module.path) in stated}

    def product(name):
        """Whether the production file ``name`` is a module users import: source by the snapshot's
        kind (a test module inside the package and a setup.py are production files and no such
        modules), in a package (its first directory, after a source root, holds an __init__.py) or
        a module by itself beside the packages. A docs/conf.py, an example and a script lie in
        directories that are no packages: their names are no interface of the project."""
        if snapshot["files"].get(name, {}).get("kind") != "source":
            return False
        parts = name.split("/")
        first = 1 if len(parts) > 1 and parts[0] in SOURCE_ROOTS else 0
        return len(parts) - first == 1 or "/".join(parts[:first + 1]) + "/__init__.py" in every
    offered, unwritten, gave = {}, 0, set()  # gave: (package, capability) of every module a name was offered for

    def offer(package, capability, wordings):
        nonlocal unwritten
        if add(capability, wordings, offered):
            gave.add((package, capability))
        else:
            unwritten += 1
    for dotted, module in modules.items():
        capability, parts = owner.get(module.path), dotted.split(".")
        if parts[0] in shown or capability is None or proposed[capability] or not product(module.path):
            continue
        if parts[-1] == "__main__":
            # python -m package runs it: a program by its name, where its text has no __main__ block to show it.
            if not any(part.startswith("_") for part in parts[:-1]):
                offer(parts[0], capability, ["Program " + module.path])
            continue
        if any(part.startswith("_") for part in parts):
            continue
        for name, node in module.defined.items():
            # Not a name an import binds anywhere in the module (also where a fallback assigns it), nor one
            # the imported module does not have (_Module.unbound), nor one the module's own __all__ leaves
            # out (an __all__ that gave no entry, being empty or a list of submodules, still says that).
            if name.startswith("_") or name in module.bound or name in module.unbound or (
                    module.exported is not None and module.readable and name not in module.exported):
                continue
            try:
                found = _entries(dotted + "." + name, node)
            except (ValueError, RecursionError):  # a definition no text can be written for
                found = [["Public name " + dotted + "." + name]]
            for wordings in found:
                offer(parts[0], capability, wordings)
    room = _within_bounds(offered, max(0, min(MAX_PROPOSED_ENTRIES, MAX_TOTAL_ENTRIES - sum(kept.values()))))
    cut = {key: len(entries) - room[key] for key, entries in offered.items() if len(entries) > room[key]}
    without = {key: entries[:room[key]] for key, entries in offered.items() if room[key]}
    return {"capabilities": {key: entries[:kept[key]] for key, entries in proposed.items() if entries},
            # A proposal without evidence, apart from the one above (see the docstring).
            "without_evidence": {
                "packages": sorted({package for package, capability in gave if capability in without}),
                "capabilities": without, "entries": sum(map(len, without.values())),
                "left_out": sum(cut.values()) + unwritten, "truncated": cut},
            "internal": sorted(key for key, entries in proposed.items() if not entries),
            "modules": len(modules), "unreadable_modules": unreadable[:50], "unresolved_exports": sorted(unresolved)[:100],
            "dropped_entries": dropped, "truncated": truncated, "truncated_names": truncated_names, "roots": sorted(top),
            # What was read of the project's ES modules (es_contract.evidence, without its entries).
            "es_modules": {key: value for key, value in es.items() if key not in ("entries", "user_files")},
            # The files outside the source that reading took evidence from: the test files of a check that
            # names them were read (convert: such a check is no check that was not inspected).
            "es_users": es["user_files"],
            "rust_modules": {key: value for key, value in rs.items() if key not in ("entries", "user_files")},
            "rust_users": rs["user_files"],
            # In a project without Python source: which capabilities own source this reading takes evidence
            # from (EVIDENCE), and which own source of another kind, each with that source's suffixes: convert
            # declares none of those internal, and what a capability owns of it keeps its structure. Both are
            # empty for a project that holds Python: it is converted as it always was.
            "read": sorted(key for key, found in languages.items() if found[0]),
            "unread": unread,
            # {dotted module: the capability that owns its file}: where convert states a name of that module.
            "owners": {dotted: owner[module.path] for dotted, module in modules.items() if module.path in owner}}


def inline_sources(check):
    """The Python sources a check carries in its own command: what follows a ``-c`` argument, also
    one that ends flags given together (``-Bc``, ``-Ic``), as _owner_program reads a program
    given in the command."""
    argv = [item for item in check.get("argv", []) if isinstance(item, str)]
    return [text for flag, text in zip(argv, argv[1:]) if re.fullmatch(r"-[A-Za-z]*c", flag)]


def _check_files(check, every, run=()):
    """The Python test files a check names: its test nodes, and the files and directories of its
    command, among ``every`` (the files that are no production source); with them ``run``, the test
    modules its command runs by name (rewrite.run_test_modules), which no such list holds: a file
    the command names as the file to run is the check's test file, whatever else lists it."""
    from .verification import pytest_program, pytest_targets

    named = {node.split("::", 1)[0] for node in check.get("test_nodes", []) if isinstance(node, str)}
    argv = [item for item in check.get("argv", []) if isinstance(item, str)]
    program = pytest_program(argv) if argv else None
    # What pytest is given to run after its name (never the value of an option: --ignore X names what it
    # leaves out), and any Python file another command names: not the words before pytest's name (an
    # interpreter called python is no directory of tests).
    words = (pytest_targets(argv, program) if program is not None else
             [item for item in argv if not item.startswith("-") and (item.endswith(".py") or "::" in item)])
    named.update(item.split("::", 1)[0].rstrip("/") for item in words)
    return sorted({name for name in every if name.endswith(".py")
                   and any(name == item or name.startswith(item + "/") for item in named if item and item != ".")}
                  | set(run))


def _es_read(check, files, read):
    """Whether ``check`` names test files of TypeScript or JavaScript and the conversion read each of them
    (``read``: the proposal's ``es_users``): its test nodes and the words of its command that are such a file
    of ``files`` (the files that are no production source) or a directory above one. What such a check takes
    of the project is then in the contract, so it is no check of which nothing is known."""
    named = {node.split("::", 1)[0].split(" > ", 1)[0] for node in check.get("test_nodes", []) if isinstance(node, str)}
    named.update(item.rstrip("/") for item in check.get("argv", [])
                 if isinstance(item, str) and item and not item.startswith(("-", "/")))
    found = {name for name in files if ecosystems.is_source(name, ecosystems.NODE)
             and any(name == item or name.startswith(item + "/") for item in named if item and item != ".")}
    return bool(found) and found <= read


def data_shares(root, inventory, carried=()):
    """The Python files of ``inventory`` that are data tables (at least code_quality.DATA_SHARE of their
    tokens are literal data) and are not carried yet: candidates for the manifest's ``carry`` list,
    which the verifier puts into every candidate unchanged. Empty when they cannot be measured. Each
    with its tokens, how many of them are literal data and whether the file is data and nothing else
    (code_quality.plain_data): {path: (tokens, data tokens, plain)}. A file is decoded as the size
    measurement decodes it (code_size.measure_code_size: by its encoding declaration, else UTF-8), so
    that its tokens here are the tokens a plan counts; one that is no text in that encoding is still
    read, with replacement characters, and is never called plain: its count would be another."""
    try:
        from .code_quality import DATA_SHARE, plain_data, python_composition
        from .code_size import _tokenizer
        encoder = _tokenizer()
    except Exception:  # no tokenizer here: nothing is proposed
        return {}
    found = {}
    for name in sorted(inventory):
        if not name.endswith(".py") or name in carried:
            continue
        try:
            target = root / name
            if target.stat().st_size > MAX_SOURCE:
                continue
            data = target.read_bytes()
            try:
                text = data.decode(tokenize.detect_encoding(io.BytesIO(data).readline)[0])
                measured = "\0" not in text
            except (UnicodeError, SyntaxError, LookupError):
                text, measured = data.decode("utf-8", errors="replace"), False
            parts = python_composition(text, encoder)
            if parts and parts.get("tokens") and parts.get("data_literal_tokens", 0) >= DATA_SHARE * parts["tokens"]:
                found[name] = (parts["tokens"], parts["data_literal_tokens"], measured and plain_data(ast.parse(text)))
        except Exception:  # unreadable, or a file no parser gets through
            continue
    return found


def _percent(part, whole):
    return round(100 * part / whole, 1) if whole else 0.0


def _ordinary_file(snapshot, root, name):
    """Whether ``name`` is a file ``snapshot`` lists as no symbolic link and that is, under the Path
    ``root``, an ordinary file reached through no link (what _carried_data and _kept may carry)."""
    entry = snapshot["files"].get(name)
    try:
        return (entry is not None and "symlink_target" not in entry and (root / name).is_file()
                and (root / name).resolve() == root.resolve() / name)
    except OSError:
        return False


def _carried_data(snapshot, shares, owned):
    """The data tables a conversion carries without being asked: the files of ``shares`` (data_shares)
    that are data and nothing else (code_quality.plain_data: a file with an import, a function, a
    class or a call beside its table holds code that a candidate has to fit, which no author could
    see or replace once the file is carried), are at least code_quality.DATA_CARRY_SHARE literal
    data and that the manifest's ``carry`` takes (capabilities._carry and _carried_in: no test
    file, an ordinary file of the reviewed original reached through no symbolic link), the largest
    first, as many as fit beside the ``owned`` entries the owner listed within
    capabilities.MAX_CARRIED. Returns them and how many did not fit."""
    from .capabilities import MAX_CARRIED
    from .code_quality import DATA_CARRY_SHARE
    from .repository import classify

    root = Path(snapshot["root"])
    pure = [name for name, (tokens, data, plain) in shares.items() if plain and data >= DATA_CARRY_SHARE * tokens
            and classify(name) != "test" and _ordinary_file(snapshot, root, name)]
    pure.sort(key=lambda name: (-shares[name][0], name))
    room = max(0, MAX_CARRIED - len(owned))
    return sorted(pure[:room]), len(pure[room:])


_PYTHON = re.compile(r"(python|pypy)[\d.]*(\.exe)?", re.IGNORECASE)  # an interpreter's file name


def _owner_contract(check, root, every, inventory):
    """Whether a check that stands as the original's own test (``role`` original, the default) is a
    program its owner wrote: a Python interpreter runs text given in the command or on standard
    input, or a script outside the repository (_owner_program), and the check names no file of
    the repository (``every``) beside production source. With an upstream commit to compare with,
    the leaf test validity never proves an original role for such a check
    (leaf_assignment._provenance), so it would be a valid test of no leaf and every leaf it covers
    would get new tests designed. Not judged: any other command (pytest, a module, a shell, a build
    tool: it may run the repository's own tests), and a check of more than one capability (a
    selection that leaves one of them out needs it adapted, and an adaptation names an original)."""
    from .leaf_assignment import _referenced

    if check.get("role", "original") != "original" or len(check.get("capabilities") or []) != 1:
        return False
    try:
        if not _owner_program(check, root):
            return False
        # Files of the repository only: what a build left in a directory the command names is none.
        return not any(name in every and name not in inventory for name in _referenced(root, check, check, None))
    except (OSError, ValueError, KeyError, TypeError, IndexError):
        return False  # not a check a job could run: the validation of the result says so


def _owner_program(check, root):
    """Whether a Python interpreter runs a program that is no file of the repository ``root``: text
    after ``-c`` or on standard input, or a script at an absolute path outside it."""
    argv = check["argv"]
    if not _PYTHON.fullmatch(Path(argv[0]).name):
        return False
    value = False
    for argument in argv[1:]:
        if value:
            value = False
        elif argument in {"-W", "-X", "--check-hash-based-pycs"}:
            value = True
        elif argument == "-m":
            return False  # a module: the repository's own, or a tool that finds its tests
        elif re.fullmatch(r"-[A-Za-z]*c", argument):
            return True
        elif argument == "-":
            break
        elif not argument.startswith("-"):
            script = Path(argument)
            return script.is_absolute() and not script.resolve().is_relative_to(root)
    return "stdin" in check  # no script: the program is read from standard input


def convert(path, manifest, *, keep_checks=False, carry=True, recover=True, accept_proposed=False, keep=None,
            inputs=None, _undo=None):
    """``manifest`` as a graph-contract manifest: every capability that declares no ``surface`` or
    ``interface`` gets the proposed one (propose; an internal one an empty ``interface``, which
    means what its absence means), the detailed knowledge library and the checks'
    references into it are left out and, unless ``keep_checks``, so is every check whose test files
    use project names outside the external contract (with the checks that adapt it, for which no
    name is stated): a test of internal names would hold the rewrite to the original's structure.
    A relative import is read as the absolute one it stands for (package_of). So is a check that is
    certainly coupled to private structure (private_structure, the forms of DEFINITE: it imports a
    private name or reads a private attribute off what it imported), in its own files or in a test
    module they import (_reached): the freeze audit flags such a check (structure_coupled_test), so
    it could not count as a valid test of a leaf, and it would stay an acceptance criterion that
    makes an author rebuild private internals. Where the reading only infers the coupling (an
    instance's private attribute, a name given or spelled in a string, an attribute a test
    replaces), and where a file the check shares with other tests has it (a conftest.py or a
    package's __init__.py above its files, in any form), the check is kept and the name it reaches
    is stated in the contract of the capability that holds it, in words, so that the author keeps
    the name from the start and the audit, which takes a stated name as no private structure,
    flags nothing: judged by file, leaving such checks out would cost far more tests than are
    coupled, and one line of a conftest.py would cost every check below it. The report lists them
    under ``checks_kept_with_names_stated``. Checks are judged against the contract as it stands
    in the end, so one that was left out only for a name another kept check had stated is kept. Capabilities the checks left out
    covered are left for the test design. The code a check carries in its own command is read like
    a test file, and what it uses is in the contract as it stands. A test module that a check runs by
    name (rewrite.run_test_modules: its pytest command names the file itself, which is production
    source by its name) is that check's test file like one under tests/, and so it is for the
    freeze audit. To every other check it stays a module of the project: a check that uses its
    private names is left out like any other, and a test file that imports it does not bring it
    along. A check whose command names no test file that can be read and carries no code
    that uses the project (``pytest`` alone, a script outside the repository) stays and is listed
    under ``checks_not_inspected``: what it tests is not known here. A kept check that stands as the
    original's own test and is a program its owner wrote (_owner_contract) becomes a ``contract``
    check, listed under ``checks_recorded_as_contracts``, unless another check adapts it.

    Unless ``recover`` is false, a check that is left out is taken apart by test function
    (recovered_tests): each test of its files is judged with what it needs, against the contract
    as it stands in the end. The tests that use nothing beyond it are written, as they stand,
    into a new test file beside the original one, which enters the manifest as a contract check
    of its own, of the capabilities whose public names those tests use and, beside them, of what
    the written file cannot be collected and run without; a file of the check that uses nothing
    beyond the contract runs as it stands, in a check of its own that is declared the same
    way. This is the one
    thing a conversion writes into the repository: a job runs from a commit, so the written
    files have to be committed before one is submitted, and the report names them
    (``recovered_files``, with the command). The report lists the left-out checks that were taken
    apart (``checks_split``: how many tests of each went where) and the checks that were added
    (``checks_recovered``); the manifest's record of what left (original_checks) holds every
    test of such a check with where it went (``disposition``), the check that runs it, or why
    it needs a test written another way, the names it uses beyond the contract and the
    capabilities it belongs to. No private name is stated in the contract for a recovered test.
    A test is recovered only where something shows which capability it tests (a name of the
    contract that it reads, a fixture or a test module that does, a module it imports or runs by
    name); one that reads no name of the project at all needs a test written another way, like
    one that reads a file no candidate can hold (recovered_tests).
    Nothing is taken apart with ``keep_checks`` (nothing is left out then). A test file is taken
    apart only as the last commit holds it: one that differs from it, or is in none, would have a
    recovered file hold what no commit does (a test written in the working tree and never
    committed), which the commit of the written files alone would make a criterion. It is not
    taken apart, its tests leave with their check, and the report names it
    (``recovery_skipped_files``: ``uncommitted_changes``), so that the owner commits or discards
    its changes and converts again. A check that selects its tests by ``-k`` or ``-m``, or
    deselects some by node id (``--deselect``), has each
    test read against them (recovered_tests.take_apart): one it deselects never ran in it and is
    recorded as ``deselected``; one whose selection cannot be read leaves the check whole
    (``recovery_skipped_checks``, why), and so does a file that the checks naming it select
    differently (``recovery_skipped_files``: ``selected_differently``). The written files are
    committed on the run's input branch and nowhere else (input_branch: a branch of nanolize's
    own, in a worktree of its own, made from the commit the user has checked out): nothing
    nanolize adds before a job is committed on a branch of the user's, and their checkout is
    not written to. So where another branch is checked out nothing is written, and neither
    where none is (a detached HEAD, a directory that is no repository): there a
    commit of the written files would belong to no branch and be lost to the owner, or could
    not be made at all. What needs no writing is recovered there as anywhere: the commit that
    is checked out may hold the files of an earlier conversion as they would be written now (a
    tag, a CI checkout, a branch the input branch was merged into). Where one file would have
    to be written or committed, the checks
    leave whole and the report says why (``recovery_skipped``). A conversion that is refused
    after it wrote its files puts back what
    stood at their paths; ``_undo``, a list when given, receives the call that does the same
    for a caller that fails after the conversion (convert_to).

    Where nothing shows a package's public surface, propose lists the public names its modules
    define as a proposal without evidence (its ``without_evidence``), and every capability of
    the package would be internal: no test could be designed for it, and a repository without
    tests would have no criterion at all. The report carries that proposal apart
    (``proposed_without_evidence``: the packages, the entries by capability, how many are listed
    and how many were left out, and PROPOSED_NOTE, which says that helper functions may be among
    them). It enters the manifest only with ``accept_proposed``: each such capability then gets
    its entries, is external, and is marked ``interface_proposed``, which a plan and a review
    show, so that whoever reads the manifest later can tell these entries from the ones that
    something showed. The report says what was written (``accepted``, ``accepted_capabilities``,
    ``accepted_entries``). Without it the capabilities are internal, as they always were. A
    capability whose contract its owner declared (external, or with entries) stands either way;
    one that is declared internal without an entry, as a conversion itself writes it, takes an
    accepted proposal, so that the manifest an earlier conversion wrote can be converted again
    to accept it. A host that wants some of the names and not others writes those into the
    manifest itself.

    Unless ``carry`` is false, the Python files that are pure data (nothing but literals assigned
    to names, and at least code_quality.DATA_CARRY_SHARE of their tokens literal data;
    _carried_data) are added to
    the manifest's ``carry`` list beside the owner's own entries: an author who cannot see the
    original could only write such a table from memory, and a carried file counts on neither side
    of the size comparison. The report names them under ``carried`` with each one's tokens and
    data share; a data table below that share, or with code beside its data, stays a suggestion
    (``carry_candidates``, with ``carry_candidate_shares``), since carrying it would copy its code
    too.

    ``keep`` (the entry option ``carry=``): what the owner wants kept as the original's beside
    that, a list of ``"auto"`` and paths of the repository. A path is a file or a folder (every
    file below it that is no test), and is refused when it matches nothing; ``"auto"`` is the
    rule that finds device kernel code (keep_rule.survey), which reads ``inputs``: the paths the
    preparation recipes declare they build from. The files go into the manifest's ``carry``, a
    capability that is then wholly carried is declared (``carried_capabilities``: owner_choice
    for a path, kept_by_rule for the rule, with what it went by in the note), and the report's
    ``carried`` says how much that is of the production source, by reason. Without ``keep``
    nothing of this is kept, and the report still lists, under ``carry_candidates``, what the
    rule would keep and what else of the repository is compiled, each with the paths to type.

    Evidence is read of the source of EVIDENCE alone. A capability that owns source and none of that kind
    is not declared internal for the want of it: its contract is its structure, in words (STRUCTURE_STANDS;
    the report's ``structure_kept``). Where no capability of the manifest owns source that is read, nothing
    is converted: the manifest returned is the one given, its knowledge and its checks as they were, with the
    keep list applied (``carry=`` is applied by the conversion, so a project of another language has to pass
    through it too), and the report says so under ``not_converted``.
    Returns ``(manifest, report)``; the result is validated."""
    from .capabilities import MAX_CARRIED, _normalize_manifest, _source_inventory
    from .leaf_assignment import _names
    from .recovered_tests import is_recovered
    from .repository import collect_snapshot, pytest_naming, pytest_settings
    from .rewrite import run_test_modules

    if not isinstance(manifest, dict) or not isinstance(manifest.get("capabilities"), list):
        raise ValueError("A manifest with capabilities is needed")
    if type(accept_proposed) is not bool:
        raise ValueError("accept_proposed must be true or false")
    proposal = propose(path, manifest)
    unshown = proposal["without_evidence"]
    # Source that is read for no evidence (propose's ``unread``). Where no capability owns any that is read,
    # nothing is converted: no capability is declared anything, and in the end the manifest is the one given
    # with the keep list applied. (No check is left out or taken apart on the way: a check is judged by the
    # project's names its test files use, and a project without source that is read has none.)
    foreign, structure_kept = proposal["unread"], []
    converted = bool(proposal["read"]) or not foreign
    result = copy.deepcopy({key: value for key, value in manifest.items() if key != "knowledge"})
    accepted = []  # the capabilities an accepted proposal was written into
    for node in result["capabilities"] if converted else ():
        entries = proposal["capabilities"].get(node.get("id"))
        # The declaration a conversion itself writes for a capability nothing shows (internal, no entry) does
        # not stand in the way of a proposal its caller accepts: the manifest in hand is usually the one an
        # earlier conversion wrote, in which every capability carries that declaration.
        unstated = node.get("surface", "internal") == "internal" and not node.get("interface")
        if not entries and accept_proposed and unstated and unshown["capabilities"].get(node.get("id")):
            # A proposal without evidence that the caller accepts: the mark stays with the capability.
            node.update(surface="external", interface=list(unshown["capabilities"][node["id"]]), interface_proposed=True)
            accepted.append(node["id"])
            continue
        if "surface" in node or "interface" in node:
            continue  # the owner's own declaration stands
        if node.get("id") in foreign:
            # It owns source of a language no evidence is read of: internal would free its author from a
            # structure that its own checks rely on. That structure is its contract, in words: the first of
            # its proposed entries (propose), before those of what is read of it.
            structure_kept.append(node["id"])
        node["surface"] = "external" if entries else "internal"
        # An internal capability lists none: the empty list means what its absence means (node_fields),
        # and whoever reads the written manifest finds the key on every capability.
        node["interface"] = entries or []
    snapshot = collect_snapshot(path)
    root, every = Path(snapshot["root"]), set(snapshot["files"])
    naming = pytest_naming(root)  # which functions of a test file pytest takes for tests, by the project's configuration
    inventory = _source_inventory(snapshot)
    external = names(result)
    top = set(proposal["roots"]) | {name.split(".")[0] for name in external}
    # A test module a check runs by name is production source by its name and that check's test file all
    # the same (bidict: pytest microbenchmarks.py): it is read like any other test file, but only for the
    # check whose command names it. To every other check it stays a module of the project, whose private
    # names are private and which no test file brings with it: the freeze keeps it as the original's only
    # for a kept check that freezes it, and where none does its author rewrites it.
    run = run_test_modules(root, result.get("checks", []), inventory, every)
    tests = _sources(root, every - set(inventory))
    texts = {**tests, **_sources(root, set().union(*run))}  # what is read: with the modules run by name
    unread = set()
    es_users = set(proposal["es_users"])  # the ES files outside the source that the proposal read
    coupling = {}  # test file -> the private structure it uses
    known = classes(result)
    evidence = module_evidence(external)
    sources = {}
    bound = module_names(root, set(inventory), evidence, sources)  # what a dotted string has to spell to be a use of the project
    members = class_members(sources)  # what a class of the project binds: which private attribute is the project's
    side = test_modules(every, inventory, evidence)       # a name under one of these is the tests' own

    def projects(found):
        """``found`` (names a source uses) without those under a test-side module."""
        return {name for name in found
                if not any(".".join(name.split(".")[:end]) in side for end in range(1, name.count(".") + 2))}
    links = {}  # test file -> the test files it brings with it (_reached)
    renamed, opaque = {}, set()  # test file -> the project names it takes from test-side modules; what was not followed

    def package(name):
        """The package the relative imports of the file ``name`` start from (package_of), named as
        the test-side modules are."""
        return package_of(name, every, evidence)

    def aliased(name, tree=None):
        """The names the test file ``name`` takes from a test-side module that binds them to names
        of the project (test_side_aliases): read once, and for text written from the file."""
        if name not in renamed:
            try:
                renamed[name] = test_side_aliases(name, tree or ast.parse(texts[name]), texts.get, top, opaque, package)
            except (KeyError, SyntaxError, ValueError, RecursionError, MemoryError):
                renamed[name] = {}
        return renamed[name]

    def coupled(name):  # read once however many checks bring the file
        if name not in coupling:
            try:
                tree = ast.parse(texts[name])
                coupling[name] = private_structure(tree, top, external, known, bound, side, aliases=aliased(name, tree),
                                                   members=members, package=package(name))
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                coupling[name] = {}
        return coupling[name]

    records = []  # per check: what it uses, what it certainly uses of private structure, what it reaches otherwise
    for check, mine in zip(result.get("checks", []), run):
        check.pop("knowledge_ids", None)
        used, files = set(), _check_files(check, every - set(inventory), mine)
        # A test file an earlier conversion wrote (recovered_tests) is the test file of the contract
        # check that names it, not one of a check that names the directory it lies in.
        files = [name for name in files if not is_recovered(name) or _names(check, check, name)]
        for name in files:
            found = uses(texts[name], top, aliases=aliased(name), package=package(name)) if name in texts else None
            if found is None:
                unread.add(name)
            used |= projects(found or set())
        private, common, shared = {}, {}, set()
        # Its own files, then the conftest.py and __init__.py above them. What a file brings is remembered
        # for the next check, except where this check's own modules run by name are among the files read.
        reached = _reached(files, {**tests, **{name: texts[name] for name in mine if name in texts}}, {}, shared) \
            if mine else _reached(files, tests, links, shared)
        for name in reached:
            held = common if name in shared else private
            held.update({found: form for found, form in coupled(name).items() if held.get(found) not in DEFINITE})
        carried = set()  # what the check's own command uses of the project (python -c "...")
        for text in inline_sources(check):
            carried |= uses(text, top) or set()
        records.append({
            "check": check, "files": files, "used": used | carried,
            "definite": {name for name, form in private.items() if form in DEFINITE},
            # What it reaches by an inferred form, and whatever a file it shares with other tests uses:
            # one line of a conftest.py is no reason to lose every check below it.
            "reaches": {**dict.fromkeys(common, "shared"),
                        **{name: form for name, form in private.items() if form not in DEFINITE}},
            # Not inspected: it names no test file that was read, of Python or (_es_read) of ES modules.
            "blind": not carried and (not files or all(name in unread for name in files))
                     and not _es_read(check, every - set(inventory), es_users)})

    # What a kept check reaches is stated where it belongs, as an entry after the name it is a member of:
    # in the capability that lists that name, else the one that owns its module. An internal capability
    # stays internal (it would lose what being internal means, and its one private name would be all a
    # test designer was given): the name goes to the check's own capability, else to the nearest
    # external one above the owner. A capability whose contract its owner declared stands as it is, and
    # its names are only reported. Stated names count against the manifest's bounds like proposed ones.
    declared = {node.get("id") for node in manifest["capabilities"]
                if isinstance(node, dict) and ("surface" in node or "interface" in node)}
    nodes = {node.get("id"): node for node in result["capabilities"]}
    holder = {found.group(1): node.get("id") for node in result["capabilities"]
              for entry in node.get("interface", []) for found in [_NAMED.match(entry)] if found}
    within = _prefixes(holder)

    def home(name, check):
        prefixes = [name.rsplit(".", count)[0] for count in range(1, name.count(".") + 1)]
        first = next((holder.get(prefix) or proposal["owners"].get(prefix) for prefix in prefixes
                      if prefix in holder or prefix in proposal["owners"]), None)
        if first in declared:
            return None
        above, parent = [], (nodes.get(first) or {}).get("parent")
        while parent in nodes and parent not in above:
            above.append(parent)
            parent = nodes[parent].get("parent")
        return next((item for item in [first, *(check.get("capabilities") or []), *above]
                     if item in nodes and item not in declared and nodes[item].get("surface") == "external"), None)

    def state(name, form, check):
        """State ``name`` in the contract; whether the contract grew."""
        target = home(name, check)
        if name in within or target is None:
            return False
        entries = nodes[target].setdefault("interface", [])
        entry = "Public name " + name + (STATED_ATTRIBUTE if form == "instance" else STATED_NAME)
        if (len(entries) >= MAX_ENTRIES or sum(map(len, entries)) + len(entry) > MAX_INTERFACE_TEXT
                or sum(len(node.get("interface", [])) for node in result["capabilities"]) >= MAX_TOTAL_ENTRIES):
            return False
        # After the entries of the name it is a member of, so that it stands with them when a large
        # capability's contract is shared out among several author calls.
        position = len(entries)
        for prefix in (name.rsplit(".", count)[0] for count in range(1, name.count(".") + 1)):
            beside = [index for index, other in enumerate(entries) for found in [_NAMED.match(other)]
                      if found and (found.group(1) == prefix or found.group(1).startswith(prefix + "."))]
            if beside:
                position = beside[-1] + 1
                break
        entries.insert(position, entry)
        holder[name] = target
        within.update(_prefixes([name]))
        return True

    def beyond(record):
        """What a check uses beyond the contract as it stands: names outside it, and private names it
        certainly uses that the contract does not state."""
        return sorted(set(outside(record["used"], holder)) | {name for name in record["definite"] if name not in within})

    # A check is judged against the contract as it stands; a name stated for a kept check may be all
    # that another check was left out for, so those left out are judged again until nothing changes.
    # A check that adapts one still left out states its names once that one is kept: should it never
    # be, the adapting check leaves with it below, and a name stated for it would stay in the contract
    # with no check that reads it.
    kept, waiting, deferred = [], list(records), []
    while waiting:
        passed = [record for record in waiting if keep_checks or not beyond(record)]
        waiting = [record for record in waiting if not any(record is other for other in passed)]
        kept += passed
        out = {record["check"].get("name") for record in waiting}
        ready = [record for record in [*deferred, *passed]
                 if record["check"].get("adapts") is None or record["check"]["adapts"] not in out]
        deferred = [record for record in [*deferred, *passed] if not any(record is other for other in ready)]
        grew = [state(name, form, record["check"]) for record in ready for name, form in sorted(record["reaches"].items())]
        if not any(grew):
            break
    left_out = {record["check"].get("name"): beyond(record)[:20] for record in waiting}
    checks = [record["check"] for record in records if any(record is other for other in kept)]
    blind = [record["check"].get("name") for record in records if record["blind"] and any(record is other for other in kept)]
    stated, unstated = {}, {}
    for record in records:
        if any(record is other for other in kept):
            for name in sorted(record["reaches"]):
                (stated if name in within else unstated).setdefault(record["check"].get("name"), []).append(name)
    # A left-out check is taken apart by test function; what uses the contract alone comes back as
    # checks of its own, and the files those need are written before the result is validated.
    apart = {"checks": [], "files": {}, "made": {}, "split": {}, "held": {}, "skipped": {}}
    # The branch that would receive the commit of the written files, which only an input branch does
    # (input_branch.is_input). Without one nothing is written (``skipped`` then says why, and ``attempted``
    # are the files that would have been).
    from .input_branch import is_input
    branch = _branch(root) if recover and waiting else None
    skipped, attempted = None, {}
    if recover and waiting:
        from . import recovered_tests

        def judged(text, name):
            """How text of the test file ``name`` is read here: the private structure it is coupled
            to, the names it uses outside the contract, every project name it uses, where the
            first stand, and the names among them that it imports or runs by a name in a string
            (private_structure's ``loaded``: a module given to importlib, a command's ``-m``
            module and what its ``-c`` source uses); None for text that does not parse. One test
            is judged, so a name that is only known when it runs counts (``unknown``): it may
            be a private one. A program the contract lists may be run by its module name
            (programs), though no name in it is in the contract, and so may a package by its
            own (``python -m pkg`` runs pkg/__main__.py, which is how its users start it)."""
            try:
                places, loaded, tree = {}, set(), ast.parse(text)
                found = private_structure(tree, top, set(holder), known, bound, side, places, aliased(name), unknown=True,
                                          loaded=loaded, members=members, package=package(name))
            except (SyntaxError, ValueError, RecursionError, MemoryError):
                return None
            loaded = projects(loaded)
            used = projects(uses(text, top, aliases=aliased(name), package=package(name)) or set()) | loaded
            return found, outside(used - (loaded & runnable), holder), used, places, loaded

        def belongs(name):
            """The external capability a project name belongs to: the one whose contract lists it or
            the name it is a member of, else the one that owns its module, and for an internal
            capability the nearest external one above it."""
            parts = name.split(".")
            for end in range(len(parts), 0, -1):
                found = holder.get(".".join(parts[:end])) or proposal["owners"].get(".".join(parts[:end]))
                seen = set()
                while found in nodes and nodes[found].get("surface") != "external" and found not in seen:
                    seen.add(found)
                    found = nodes[found].get("parent")
                if found in nodes and nodes[found].get("surface") == "external":
                    return found
            return None
        implied = {}

        def implies(key):
            """The capabilities every selection holds that holds ``key``: what it depends on and its
            parents, followed in turn (capabilities._closure)."""
            if key not in implied:
                seen, pending = set(), [key]
                while pending:
                    node = nodes.get(pending.pop()) or {}
                    for item in [*(node.get("depends_on") or []), node.get("parent")]:
                        if isinstance(item, str) and item in nodes and item not in seen:
                            seen.add(item)
                            pending.append(item)
                implied[key] = seen - {key}
            return implied[key]
        permanent = {item for key, node in nodes.items() if node.get("required") is True for item in {key, *implies(key)}}

        def reduced(found):
            """The capabilities a check declares for tests that use those of ``found``: without one
            that a selection always holds beside another of them (the other depends on it or lies
            below it, or it is a permanent foundation), so that the check is retained exactly
            when its tests can run and is never one that needs adapting for such a pair."""
            found = {key for key in found if key in nodes}
            apex = {key for key in found if not any(key in implies(other) for other in found - {key})} or found
            return sorted(apex - permanent or apex)
        # The test files a kept check runs whole, by a pytest command that names them or a directory above.
        running = {}
        for record in kept:
            argv = record["check"].get("argv") or []
            for name in record["files"] if recovered_tests.command(argv, "", "") is not None else ():
                if recovered_tests.selectors(argv, name) is None:
                    running.setdefault(name, record["check"].get("name"))
        # The programs the contract lists, by module name, and the files a candidate holds as the original
        # has them whoever writes it (the owner's carry list).
        runnable = programs(result, set(inventory), None, evidence) | {name for name in bound if name.endswith(".__main__")}
        carried_files = {name for name in result.get("carry") or [] if isinstance(name, str)} \
            if isinstance(result.get("carry"), list) else set()
        # A test file is taken apart as the last commit holds it, or not at all: what the working tree
        # alone holds would be written into a recovered file, and committed with it as a criterion.
        originals = sorted({name for record in waiting for name in record["files"] if not is_recovered(name)
                            and PurePosixPath(name).name not in {"conftest.py", "__init__.py"}})
        held = dict.fromkeys(_uncommitted(root, originals)[0] if originals and (branch or _in_repository(root)) else (),
                             UNCOMMITTED)
        apart = recovered_tests.take_apart(
            [(record["check"], record["files"]) for record in waiting],
            recovered_tests.Recovery(judged, tests, _reached, belongs, reduced, top, texts, aliased, every,
                                     carried_files, permanent, naming),
            {check.get("name") for check in result.get("checks", []) if isinstance(check, dict)}, reduced, running,
            every, held, pytest_settings(root))
        if not is_input(branch) and _to_commit(root, apart["files"]):
            # Asked only now, when it is known what would have to be written: a commit that holds the
            # files of an earlier conversion as they stand needs no branch to be recovered from.
            attempted, skipped = apart["files"], _no_branch(root) if branch is None else OWNER_BRANCH % branch
            apart = {"checks": [], "files": {}, "made": {}, "split": {}, "held": apart["held"], "skipped": apart["skipped"]}
        checks += apart["checks"]
    removed = set(left_out)
    while True:  # a check that adapts one that was left out goes with it
        dependent = {check.get("name") for check in checks if check.get("adapts") in removed}
        if not dependent:
            break
        removed |= dependent
        left_out.update({name: ["adapts a check that was left out"] for name in dependent})
        checks = [check for check in checks if check.get("name") not in dependent]
    stated = {name: found for name, found in stated.items() if name not in removed}
    unstated = {name: found for name, found in unstated.items() if name not in removed}

    def beyond_part(file, module):
        """Whether one test's part of the file ``file`` (original_checks.reduced) uses something
        beyond the contract as it stands: a project name outside it, or private structure in any
        form, the inferred ones too (an instance's private attribute, a name in a string, also one
        that is only known when the test runs). A whole check is kept for an inferred form and
        the name stated; a test that left with its check is called public only when a reading
        finds nothing of the kind."""
        private = private_structure(module, top, external, known, bound, side, aliases=aliased(file), unknown=True,
                                    members=members, package=package(file))
        used = projects(uses(ast.unparse(module), top, aliases=aliased(file), package=package(file)) or set())
        return bool(outside(used, holder)) or any(name not in within for name in private)

    # What left is kept in the manifest itself (original_checks), with the owner's entry and the test
    # functions of its files: the plan, the review and the job read it there, and a report alone
    # (checks_left_out) was read by nothing after the conversion.
    departed = []
    for record in records:
        name = record["check"].get("name")
        if name not in removed:
            continue
        adapts = not any(record is other for other in waiting)  # kept by itself, and gone with the check it adapts
        tests, cut, by_file = [], False, {}
        for file in sorted(file for file in record["files"] if file in texts):  # each file with its own names
            found, cut = original_checks.tests_of({file: texts[file]}, lambda module, file=file: beyond_part(file, module),
                                                  naming)
            by_file[file] = found
            tests, cut = (tests + found)[:original_checks.MAX_TESTS], cut or len(tests + found) > original_checks.MAX_TESTS
        taken = apart["split"].get(name)
        if taken is not None:
            # Taken apart by test function (recovered_tests): each test with where it went, which
            # every reader takes before ``coupled``; and the check that runs it where one does. The
            # tests of a file of it that was not taken apart (held) left with it, as a reading finds them.
            rest = [test for file in sorted(by_file) if file in apart["held"] for test in by_file[file]]
            cut = len(taken) + len(rest) > original_checks.MAX_TESTS
            tests = ([{"id": entry["id"], "coupled": entry["disposition"] in {"migrate", "internal"},
                       **{key: entry[key] for key in ("disposition", "check", "reason", "names", "capabilities")
                          if key in entry}} for entry in taken] + rest)[:original_checks.MAX_TESTS]
        departed.append({
            "name": name, "check": record["check"], "files": [file for file in record["files"] if file in texts],
            "left_out": ("adapts" if adapts else "split" if taken is not None else
                         "private_structure" if any(found not in within for found in record["definite"])
                         else "outside_contract"),
            "names": [] if adapts else left_out[name], "tests": tests, **({"tests_truncated": True} if cut else {})})
    if departed:
        earlier = [entry for entry in result.get("original_checks", [])
                   if isinstance(entry, dict) and entry.get("name") not in removed]
        result["original_checks"] = earlier + departed
    adapted = {check.get("adapts") for check in checks}
    contracts = [check for check in checks
                 if check.get("name") not in adapted and _owner_contract(check, root, every, inventory)]
    for check in contracts:
        check["role"] = "contract"
    if "checks" in result:
        result["checks"] = checks
    listed = result.get("carry") if isinstance(result.get("carry"), list) else []
    shares = data_shares(root, inventory, set(listed))
    added, unfit = _carried_data(snapshot, shares, listed) if carry else ([], 0)
    if added:
        result["carry"] = sorted({*listed, *added})
    wanted = _kept(path, snapshot, keep, inputs, listed)
    if wanted["files"]:
        carried_now = sorted({*listed, *added, *wanted["files"]})
        if len(carried_now) > MAX_CARRIED:
            raise ValueError(f"carry would keep {len(carried_now)} files of the original, and a manifest carries at most "
                             f"{MAX_CARRIED}: name fewer paths, or leave out auto and name the directories to keep")
        result["carry"] = carried_now
    # Why each file this conversion carries is kept, file by file (the manifest's carry_reasons): a data table
    # it carries unasked, a path its owner named, the rule. The owner's own entries of the list get none.
    why = {**(result["carry_reasons"] if isinstance(result.get("carry_reasons"), dict) else {}),
           **{name: DATA_TABLE for name in added}, **{name: entry["reason"] for name, entry in wanted["files"].items()}}
    if why:
        result["carry_reasons"] = {name: why[name] for name in sorted(why)}
    written, before = {"written": [], "changed": [], "unchanged": []}, {}
    # Files an earlier conversion wrote that this one does not write and no kept check runs: left
    # where they are (they are the owner's to remove), and named in the report. Not the files this
    # conversion would write with a branch checked out: those are in use as soon as there is one.
    in_use = {name for record in kept for name in record["files"]} | set(apart["files"]) | set(attempted)
    stale = sorted(name for name in every - set(inventory) if is_recovered(name) and name not in in_use
                   and name in texts and _written_from(texts[name])
                   and apart["held"].get(_written_from(texts[name])) != UNCOMMITTED)
    if apart["files"]:
        # First without the new checks, and without the record that names them: a manifest that no
        # job could run is refused before a file is written.
        _normalize_manifest({**{key: value for key, value in result.items() if key != "original_checks"},
                             "checks": [check for check in result.get("checks", [])
                                        if check.get("name") not in apart["made"]]}, root, inventory, True)
        from . import recovered_tests
        before = recovered_tests.contents(root, apart["files"])
        written = recovered_tests.write(root, apart["files"])
        if _undo is not None:
            _undo.append(lambda: recovered_tests.restore(root, before))
    try:
        normalized, owned, _ = _normalize_manifest(result, root, inventory, True)  # refuses what no job could run
    except Exception:
        if before:  # a manifest that is refused leaves none of its files behind
            from . import recovered_tests
            recovered_tests.restore(root, before)
        raise
    kept_capabilities = _kept_capabilities(result, owned, wanted, inventory)
    if kept_capabilities:  # the capabilities that are wholly kept now, each with why: validated like the owner's own
        result["carried_capabilities"] = [*(result.get("carried_capabilities") or []), *kept_capabilities]
        try:
            normalized, owned, _ = _normalize_manifest(result, root, inventory, True)
        except Exception:
            if before:
                from . import recovered_tests
                recovered_tests.restore(root, before)
            raise
    wanted["notes"] += _beside_kept(result, kept_capabilities, wanted)
    uncommitted, ignored = _uncommitted(root, [*written["written"], *written["changed"], *written["unchanged"]])
    suggested = sorted(name for name in shares if name not in added and name not in wanted["files"])
    carried_tokens = sum(shares[name][0] for name in added)
    measured = _measured_tokens(path, snapshot, listed) if added or wanted["files"] else None
    kept_tokens = sum(entry["tokens"] for entry in wanted["files"].values())
    carried_listed = ([{"path": name, "tokens": shares[name][0], "data_percent": _percent(shares[name][1], shares[name][0])}
                       for name in added]
                      + [{"path": name, "tokens": entry["tokens"], "reason": entry["reason"]}
                         for name, entry in sorted(wanted["files"].items())])
    # A check an earlier test design kept as pinned is no check of its capability's own (capabilities.pinned_checks),
    # and neither is a count check (capabilities.count_checks).
    covered = {name for check in checks if check.get("pinned") is not True and check.get("count") is not True
               for name in check.get("capabilities", [])}
    reached = reaching(normalized["capabilities"], {node["id"] for node in normalized["capabilities"]})
    report = {"schema_version": 1, "operation": "graph_contract_proposal",
                    "external_capabilities": sum(node.get("surface") == "external" for node in result["capabilities"]),
                    "internal_capabilities": sum(node.get("surface") == "internal" for node in result["capabilities"]),
                    "interface_entries": sum(len(node.get("interface", [])) for node in result["capabilities"]),
                    "knowledge_library_removed": "knowledge" in manifest,
                    "checks_kept": len(checks), "checks_left_out": left_out,
                    # The same checks as the manifest now records them (original_checks): how many test
                    # functions left acceptance with them, and how many of those use only the public
                    # interface as far as a reading of the files tells. Functions as written, not cases
                    # run, and each once: a test that two of the checks name is one test.
                    **({"original_checks": _left_counts(departed)} if departed else {}),
                    # The left-out checks that were taken apart by test function: how many of their
                    # tests are kept in their file as it stands, recovered into a written file, need
                    # another way of testing what they protect, use private names alone or hold no
                    # statement (and, where there are any, how many the check's own selection deselects:
                    # -k, -m, --deselect);
                    # and the checks that now run the first two kinds.
                    "checks_split": {name: {**_split_counts(entries),
                                            "checks": sorted({entry["check"] for entry in entries if "check" in entry})}
                                     for name, entries in apart["split"].items()},
                    # The checks that were added for them: the file each runs, the original test file
                    # it was written from (the same file where it runs as it stands), its tests and
                    # the capabilities whose public names those use.
                    "checks_recovered": apart["made"],
                    # The test files this conversion wrote into the repository, beside the original
                    # ones. A job runs from a commit: ``commit`` are those that are not committed as
                    # they stand, ``command`` commits exactly them. ``commit_identity`` says whose
                    # commit that is, as Git itself will have it: ``owner`` where an author and a
                    # committer are set for the repository (its or the account's configuration, the
                    # environment), ``nanolize`` where neither is (the command then names that
                    # identity itself, so that the commit neither stops nor carries one that Git
                    # composes from the account's name and the host's), ``mixed`` where only one is;
                    # ``commit_author`` and ``commit_committer`` say it for each. ``branch`` is the
                    # branch that is checked out, which receives the commit: an input branch
                    # (input_branch), never a branch of the user's. ``ignored`` are those
                    # of them that an ignore rule of the repository matches: the job needs them in
                    # its commit all the same, so the command adds them with --force. ``discard``
                    # is the command for an owner who declines the commit: it takes exactly the
                    # paths under ``commit`` back to what the last commit holds (a file that is in
                    # no commit is removed, whichever conversion wrote it). ``stale`` are files an
                    # earlier conversion wrote that nothing runs any more.
                    "recovered_files": {**written, "commit": uncommitted, "stale": stale, **({
                        **_commit_of(root, uncommitted, ignored), "branch": branch,
                        "discard": _discard_command(root, uncommitted),
                        **({"ignored": ignored} if ignored else {})} if uncommitted else {})},
                    # Why no left-out check was taken apart though recovery was on: no branch is checked
                    # out, or the directory is no repository, and a file would have to be committed.
                    **({"recovery_skipped": skipped} if skipped else {}),
                    # The test files of left-out checks that were not taken apart, and why: one that differs
                    # from the last commit or is in none (``uncommitted_changes``: commit or discard its
                    # changes and convert again), one that the checks naming it select differently by -k,
                    # -m or --deselect (``selected_differently``). Their tests left with their checks.
                    **({"recovery_skipped_files": dict(sorted(apart["held"].items()))} if apart["held"] else {}),
                    # The left-out checks that were not taken apart because what their -k, -m or --deselect
                    # selects could not be read statically, each with why.
                    **({"recovery_skipped_checks": dict(sorted(apart["skipped"].items()))} if apart["skipped"] else {}),
                    # Kept, and the names they reach by a form a reading only infers (an instance's private
                    # attribute, a name in a string, an attribute they replace) are stated in the contract.
                    "checks_kept_with_names_stated": {name: found[:20] for name, found in stated.items()},
                    # The same, where the name could not be stated (the owner declared that capability's
                    # contract, no external capability could take it, or the manifest's bounds were
                    # reached): the freeze audit warns of these (inferred_structure_coupling).
                    **({"checks_kept_with_names_not_stated": {name: found[:20] for name, found in unstated.items()}}
                       if unstated else {}),
                    # Kept without knowing what they test: no test file of theirs could be read here.
                    "checks_not_inspected": sorted(name for name in blind if name not in removed),
                    # Programs their owner wrote (code in the command, a script outside the repository) that
                    # stood as the original's own tests, a role the leaf test validity cannot prove for them.
                    "checks_recorded_as_contracts": sorted(check.get("name") for check in contracts),
                    "unreadable_test_files": len(unread),
                    # Names a test file takes from a test-side module that does not show what they are
                    # (``file: name``: the result of a call, a star import): what a test reads off one
                    # is not seen here, so a check that uses it may reach private names unnoticed.
                    **({"test_side_names_not_followed": sorted(opaque)[:50]} if opaque else {}),
                    # Where nothing shows a package's public surface: the names its public modules define,
                    # as a proposal without evidence (see the docstring), and whether this conversion was
                    # asked to accept it (the capabilities are then external and marked interface_proposed).
                    # ``accepted`` says what was written, not what was asked: the capabilities that now
                    # carry their proposal, and how many entries those are. The field is there whenever
                    # something was offered or left out for want of room.
                    **({"proposed_without_evidence": {
                        **unshown, "accepted": bool(accepted), "accepted_capabilities": accepted,
                        "accepted_entries": sum(len(unshown["capabilities"][key]) for key in accepted),
                        "note": PROPOSED_NOTE}} if unshown["capabilities"] or unshown["left_out"] else {}),
                    "external_capabilities_without_check": sorted(
                        node["id"] for node in result["capabilities"]
                        if node.get("surface") == "external" and node["id"] not in covered),
                    # Internal capabilities with source, without a check of their own, that no external one
                    # depends on or holds: nothing the external contract shows reaches them, so no check
                    # verifies them and a rewrite may leave them out. Declare what uses them (depends_on),
                    # give them an interface, or leave them out.
                    "internal_capabilities_not_reached": sorted(name for name, found in reached.items()
                                                                if not found and owned[name] and name not in covered),
                    "modules_read": proposal["modules"], "unreadable_modules": proposal["unreadable_modules"],
                    "unresolved_exports": proposal["unresolved_exports"],
                    "dropped_entries": proposal["dropped_entries"],
                    # Per capability, the entries its contract had no room for; under CARRY_TRUNCATED the
                    # pure data files the carry list had no room for (they stay candidates).
                    "truncated": {**proposal["truncated"], **({CARRY_TRUNCATED: unfit} if unfit else {})},
                    # Pure data: an author would only copy it. These files were added to the manifest's
                    # carry list, which the verifier puts into every candidate unchanged and uncounted.
                    # The report names CARRIED_LISTED of them at most and counts the rest (files_not_listed, only
                    # where there are any): the tables first. The manifest's carry holds them all.
                    "carried": {"files": carried_listed[:CARRIED_LISTED],
                                **({"files_not_listed": len(carried_listed) - CARRIED_LISTED}
                                   if len(carried_listed) > CARRIED_LISTED else {}),
                                "tokens": carried_tokens + kept_tokens,
                                # Of the original's measured source and configuration tokens, these files
                                # among them (all of them: the tables and what the owner asked to keep; before,
                                # the tokens were of both and the share of the tables alone); None when the
                                # original could not be measured here.
                                "share_percent": (_percent(carried_tokens + kept_tokens, measured) if measured
                                                  else None if added or wanted["files"] else 0.0),
                                # Only where the owner asked for files to be kept (``keep``): how much of the
                                # production source this conversion carries, and by which reason.
                                **(_kept_summary(wanted, added, shares) if keep else {})},
                    # What else could be carried, each with the paths to type and why: what carry=auto would
                    # keep where it was not asked for (by_rule), the other compiled code, the hinted files,
                    # and the data tables that are not carried (below the share that is carried unasked, or
                    # left out by --no-carry or for want of room; each one's share of literal data is under
                    # carry_candidate_shares).
                    "carry_candidates": _candidates(wanted, suggested[:200], shares, owned, result.get("carry") or []),
                    # What the rule or a named folder could not do as its owner meant it, in sentences for the
                    # host to pass on: never a silent "nothing kept".
                    **({"carry_notes": wanted["notes"]} if wanted["notes"] else {}),
                    "carry_candidate_shares": {name: _percent(shares[name][1], shares[name][0]) for name in suggested[:200]},
                    "limitations": [
                        PYTHON_STATIC,
                        "Settings, registered names, file formats and messages users rely on are not found "
                        "by reading names: add them to the capability's interface in plain words.",
                        "A capability left without a check gets behavior tests from the test design when a job freezes.",
                        "A check listed under checks_not_inspected, and a kept check that reaches internal names "
                        "through an object a fixture hands it or through a helper outside the test files, still "
                        "holds the rewrite to those names: review them. Private names are looked for in a check's "
                        "own test files, the conftest.py above them and the test modules they import, by file. "
                        "A check that is left out is taken apart by test function (checks_split) unless "
                        "--no-recover was given: the tests that use the contract alone are written into a new "
                        "test file beside the original one and run by a contract check of their own "
                        "(checks_recovered). Commit the written files before submitting a job "
                        "(recovered_files). The rest is recorded in the manifest (original_checks, each test "
                        "with its disposition and the reason) and is not in the acceptance until a test "
                        "written another way stands for it.",
                        "A test file is taken apart only as the last commit holds it. One that differs from that "
                        "commit, or is in none, is not (recovery_skipped_files: uncommitted_changes): its tests "
                        "leave with their check. Commit or discard its changes, then convert again to recover them.",
                        "A test that its check's own selection deselects (a -k or -m expression, a node id given "
                        "to --deselect) never ran in that check and is recorded as deselected, neither recovered "
                        "nor unverified. Where what the check "
                        "selects cannot be read statically (recovery_skipped_checks), or the checks that run a file "
                        "select it differently (recovery_skipped_files: selected_differently), the check or the "
                        "file is not taken apart.",
                        "A recovered test is found by reading: what it needs of its file is taken by name, a "
                        "test defined by an assignment or made when the file runs is not seen, and nothing "
                        "says here that a written file passes on the original. A job measures that like "
                        "any check's.",
                        "A name stated for a kept check (checks_kept_with_names_stated) tells the author to keep "
                        "the name, not what the check does with it: review those entries.",
                        "Python files that are data and nothing else (literals assigned to names: no import, "
                        "function, class or call) and at least 90% literal data are in the manifest's carry "
                        "list (carried) unless --no-carry was given: the verifier puts them into every "
                        "candidate unchanged, no author writes them and they count on neither side of the "
                        "size comparison. A data table below that share, or with code beside its data, is only "
                        "listed (carry_candidates, with its share under carry_candidate_shares): carry it when "
                        "its data is a table users rely on, knowing that its code is then carried as it stands "
                        "too and that no author sees or replaces it."]}
    if proposal["es_modules"]["files"]:
        # What the conversion read of the project's TypeScript and JavaScript (es_contract.evidence): the files,
        # the exports fixed, the package's entry points, and the private names a test takes, which are fixed too.
        read = report["es_modules"] = proposal["es_modules"]
        report["limitations"] = [static_limitation(proposal["modules"], read, proposal.get("rust_modules"))
                                 if line == PYTHON_STATIC else line
                                 for line in report["limitations"]] + [ES_CHECKS] + [
            "Of TypeScript and JavaScript an export's name is fixed, for the file a user takes it from: the members of "
            "a class or of a namespace are not listed, and what a file does when it is imported for its effect is "
            "held only by the file staying at its path."]
        if read["entry_points_not_found"]:
            report["limitations"].append(
                "The package.json names entry points of which no source file was found (es_modules."
                "entry_points_not_found): what users reach through them is fixed only where a test takes it.")
        if read["unfollowed"]:
            report["limitations"].append(
                "Some imports of the project's tests and scripts were not followed to a file (es_modules.unfollowed: an "
                "alias of a tsconfig, a path no file answers): the capabilities they could reach keep their structure "
                "(es_modules.unfollowed_capabilities), since any of their exports may be taken.")
    if proposal.get("rust_modules", {}).get("files"):
        read = report["rust_modules"] = proposal["rust_modules"]
        if not proposal["es_modules"]["files"]:
            report["limitations"] = [static_limitation(proposal["modules"], proposal["es_modules"], read)
                                     if line == PYTHON_STATIC else line for line in report["limitations"]]
        else:
            report["limitations"][0] += (
                f" Of Rust, {read['files']} files were read by their pub items, pub use re-exports and test imports, "
                f"{read['users']} of them outside the source (tests, examples, benches).")
        if read["entry_points_not_found"]:
            report["limitations"].append(
                "Cargo.toml names a library path of which no source file was found (rust_modules."
                "entry_points_not_found): what users reach through it is fixed only where a test takes it.")
        if read["unresolved"]:
            report["limitations"].append(
                "Some imports of the project's tests and examples were not resolved to a public item "
                "(rust_modules.unresolved).")
    if proposal["truncated_names"]:
        # The exports of ES modules that did not fit a capability's list, by capability (at most MAX_CUT_NAMED
        # each; ``truncated`` has the count): the capability's last entry says that they stand as they are.
        report["truncated_names"] = proposal["truncated_names"]
    if structure_kept:
        # The capabilities of this manifest whose source is read for no evidence: external, their structure
        # their contract (STRUCTURE_STANDS). No knockout reaches their code either: what verifies a rewrite
        # of them is the project's own checks.
        report["structure_kept"] = sorted(structure_kept)
    if not converted:
        given = copy.deepcopy(manifest)
        given.update({key: result[key] for key in ("carry", "carry_reasons") if key in result})
        result = _normalize_manifest(given, root, inventory, True) and given
        report.update(knowledge_library_removed=False, not_converted=NOT_CONVERTED % ", ".join(
            sorted({suffix for suffixes in foreign.values() for suffix in suffixes})))
    return result, report


_DISPOSITIONS = original_checks.DISPOSITIONS  # where a test of a check that was taken apart went


def _split_counts(entries):
    """How many tests of a check that was taken apart went each way (_DISPOSITIONS); ``deselected``
    only where its own selection (-k, -m, --deselect) deselects any."""
    counts = {kind: sum(entry["disposition"] == kind for entry in entries) for kind in _DISPOSITIONS}
    if not counts["deselected"]:
        del counts["deselected"]
    return counts


def _left_counts(departed):
    """The counts a conversion reports of the checks it recorded as left out: the checks, their
    distinct test functions, and how many of those use only the public interface."""
    found = {test["id"]: test for entry in departed for test in entry["tests"]}
    return {"checks": len(departed), "tests": len(found),
            "public_tests": sum(original_checks.public(test) is True for test in found.values())}


def _written_from(text):
    from .recovered_tests import written_from
    return written_from(text)


NO_BRANCH = ("No branch is checked out in the repository (a detached HEAD): the tests of the left-out checks were "
             "not recovered, since the commit of their files would belong to no branch and be lost to the owner. "
             "Check out a branch and convert again to keep them in the acceptance.")


# With the name of the branch that is checked out.
OWNER_BRANCH = ("The branch that is checked out (%s) is no input branch of nanolize's, and nanolize commits nothing "
                "on a branch of the owner's: the tests of the left-out checks were not recovered, since their files "
                "would have to be written and committed here. Open the run's input branch (nanolize input-branch, "
                "MCP open_input_branch) and convert again with the path it names, to keep them in the acceptance.")


NO_REPOSITORY = ("The directory is in no Git repository (or Git could not be asked): the tests of the left-out "
                 "checks were not recovered, since a job runs from a commit and the files written for them would "
                 "be in none. Put the project under Git, commit it and convert again to keep them in the acceptance.")


UNCOMMITTED = "uncommitted_changes"  # recovery_skipped_files: a test file that differs from the last commit, or is in none


def _in_repository(root):
    """Whether Git finds a work tree of a repository at ``root``."""
    import subprocess

    from .repository import run_git
    try:
        inside = run_git(Path(root), "rev-parse", "--is-inside-work-tree", timeout=30)
    except (OSError, ValueError, subprocess.SubprocessError):
        return False
    return inside.returncode == 0 and inside.stdout.strip() == b"true"


def _no_branch(root):
    """Why no commit can be made on a branch of ``root`` (_branch gave None): NO_BRANCH where
    Git finds a repository there (a detached HEAD), else NO_REPOSITORY."""
    return NO_BRANCH if _in_repository(root) else NO_REPOSITORY


def _to_commit(root, files):
    """Whether one of the recovered test files ``files`` (recovered_tests.take_apart) would have
    to be written, or committed as it stands: what cannot be done where no branch is checked
    out. False where every one of them is in the last commit as this conversion would write it
    (apart from layout, as write reads a file a hook formatted), and for no file at all. A
    file of that name the conversion would refuse to write over counts as one to write."""
    from . import recovered_tests
    if not files:
        return False
    try:
        planned = recovered_tests.planned(root, files)
    except ValueError:
        return True
    return bool(planned["written"] or planned["changed"] or _uncommitted(root, planned["unchanged"])[0])


def _branch(root):
    """The short name of the branch that is checked out in the repository ``root``; None for a
    detached HEAD, for a directory that is no repository and where Git cannot be asked."""
    import subprocess

    from .repository import run_git
    try:
        result = run_git(Path(root), "symbolic-ref", "--quiet", "--short", "HEAD", timeout=30)
    except (OSError, ValueError, subprocess.SubprocessError):
        return None
    name = result.stdout.decode("utf-8", errors="replace").strip()
    return name if result.returncode == 0 and name else None


def _uncommitted(root, paths):
    """``(uncommitted, ignored)`` for the files ``paths``: those that are not in the repository's
    last commit as they stand (new, or changed since), which have to be committed before a job
    runs from that commit; and those of them that Git does not track and does not list as
    untracked either, because an ignore rule of the repository matches them. An ignored file is
    in no commit, and a review that found nothing to commit would start a job whose tree lacks
    it. All of them, none as ignored, where Git cannot say.

    ``paths`` are paths from ``root``, as ls-files gives them back; status gives them from the top
    of the repository, which is above ``root`` where the project is a directory of a larger one."""
    import subprocess

    from .repository import run_git
    if not paths:
        return [], []
    try:
        status = run_git(Path(root), "status", "--porcelain", "-z", "--untracked-files=all", "--", *paths, timeout=60)
        listed = run_git(Path(root), "ls-files", "-z", "--", *paths, timeout=60)
        prefix = run_git(Path(root), "rev-parse", "--show-prefix", timeout=30)
    except (OSError, ValueError, subprocess.SubprocessError):
        return sorted(paths), []
    if status.returncode or listed.returncode or prefix.returncode:
        return sorted(paths), []
    top = prefix.stdout.decode("utf-8", errors="replace").rstrip("\n")  # root's directory from the top, "" at the top
    changed = {entry[3 + len(top):] for entry in status.stdout.decode("utf-8", errors="replace").split("\0")
               if len(entry) > 3 and entry[3:].startswith(top)}
    tracked = set(listed.stdout.decode("utf-8", errors="replace").split("\0"))
    ignored = sorted(name for name in paths if name not in changed and name not in tracked)
    return sorted(name for name in paths if name in changed or name in ignored), ignored


# Who commits the written test files where Git has no identity for the repository: the name
# nanolize commits under wherever it commits itself (leaf_test_design._git).
COMMIT_IDENTITY = ("nanolize", "nanolize@localhost")


def _commit_identity(root):
    """``(author, committer, given)``: whose the author and the committer of the reported commit
    in the repository ``root`` will be, each ``owner`` or ``nanolize``, and whether the command
    has to name nanolize's identity for it (``given``).

    Git itself answers (``git var``), told to take an identity only from where one is set
    (``user.useConfigOnly``): the repository's or the account's configuration, or the
    environment. An identity is the owner's only where the owner set it. Where none is set, Git
    left to itself composes one from the account's name and the host's (``<account>@<host>``),
    which nobody chose and which puts the names of the account and the machine into a commit
    that may be pushed; on a host without a domain it stops with "Author identity unknown"
    instead, after ``git add`` has staged the file. In both cases the command gives
    COMMIT_IDENTITY as ``user.name`` and ``user.email``, and the report says the commit is
    nanolize's. Git takes those only where it has nothing more particular: with an author in
    the environment (GIT_AUTHOR_NAME and GIT_AUTHOR_EMAIL) and no committer, the commit's
    author is that one and only its committer is nanolize. So Git is asked a second time, with
    the identity given, and each of the two is ``nanolize`` only where the answer is exactly
    that identity. Both ``owner`` and nothing given where Git cannot be asked: the command is
    then the one its owner would run."""
    import subprocess

    from .repository import run_git
    roles = ("GIT_AUTHOR_IDENT", "GIT_COMMITTER_IDENT")
    given = [option for key, value in zip(("user.name", "user.email"), COMMIT_IDENTITY) for option in ("-c", key + "=" + value)]
    ours = "{} <{}> ".format(*COMMIT_IDENTITY)
    try:
        if all(run_git(Path(root), "-c", "user.useConfigOnly=true", "var", role, timeout=30).returncode == 0
               for role in roles):
            return "owner", "owner", False
        answers = [run_git(Path(root), *given, "var", role, timeout=30) for role in roles]
    except (OSError, ValueError, subprocess.SubprocessError):
        return "owner", "owner", False
    author, committer = ("nanolize" if answer.returncode or answer.stdout.decode("utf-8", errors="replace").startswith(ours)
                         else "owner" for answer in answers)
    return author, committer, True


def _commit_of(root, paths, ignored):
    """What a report says of the commit of the recovered test files ``paths``: the command, and
    whose commit it will be (``commit_identity``: ``owner``, ``nanolize``, or ``mixed`` where
    author and committer differ; ``commit_author`` and ``commit_committer`` say it for each)."""
    author, committer, given = _commit_identity(root)
    return {"command": _commit_command(paths, COMMIT_IDENTITY if given else None, bool(ignored)),
            "commit_identity": author if author == committer else "mixed",
            "commit_author": author, "commit_committer": committer}


def _discard_command(root, paths):
    """The one command that takes the uncommitted recovered test files ``paths`` back to what the
    last commit holds, for an owner who declines their commit: whatever of them is staged is
    unstaged, a file the commit holds is restored from it, and a file that is in no commit is
    removed (also one an earlier conversion wrote and nobody committed, which ``git checkout``
    does not know, and one that an ignore rule matches). Nothing else of the working tree is
    touched."""
    import shlex
    import subprocess

    from .repository import run_git
    try:
        listed = run_git(Path(root), "ls-tree", "-r", "--name-only", "-z", "HEAD", "--", *paths, timeout=60)
        held = set(listed.stdout.decode("utf-8", errors="replace").split("\0")) if listed.returncode == 0 else set()
    except (OSError, ValueError, subprocess.SubprocessError):
        held = set()

    def names(chosen):
        return " ".join(shlex.quote(name) for name in chosen)
    restored, removed = [name for name in paths if name in held], [name for name in paths if name not in held]
    return " && ".join(["git reset -q -- " + names(paths),
                        *(["git checkout -- " + names(restored)] if restored else []),
                        *(["rm -f -- " + names(removed)] if removed else [])])


def _commit_command(paths, identity=None, force=False):
    """The one command that commits exactly ``paths``, and nothing else of the working tree; with
    ``identity`` (name, email), with that ``user.name`` and ``user.email``, for a repository in
    which no author or no committer is set (_commit_identity): the owner's own identity is
    used wherever there is one. With
    ``force`` the files are added though an ignore rule matches one of them, as nanolize adds
    the tests it designs (leaf_test_design.commit_tests)."""
    import shlex
    names = " ".join(shlex.quote(name) for name in paths)
    given = "" if identity is None else "".join(
        " -c " + shlex.quote(key + "=" + value) for key, value in zip(("user.name", "user.email"), identity))
    return ("git add " + ("--force " if force else "") + "-- " + names + " && git" + given
            + " commit -m 'Add the test files nanolize recovered' -- " + names)


def require_recovered_files(root, manifest, tracked):
    """Refuse (ValueError) a review of ``manifest`` in the repository ``root`` while the commit it
    would run from lacks a test file of a check that a conversion added for recovered tests
    (recovered_tests.is_recovered_check). ``tracked`` are the files of that commit, as paths from
    ``root``: the review has made sure by then that the checkout is at the commit and that no
    tracked file differs from it.

    A job runs from the commit. A recovered check whose file is not in it has nothing to run:
    it fails on the original and is no criterion, while the manifest's record counts its tests
    as kept. A file that an ignore rule of the repository matches is the case nothing else
    refuses: Git lists nothing to commit, and the snapshot does not hold the file either. The
    error names each path and the check that runs it, and the one command that commits them
    (the conversion's own, ``recovered_files.command``); for a file that is not in the working
    tree either, that the conversion has to write it. Where the checkout is on no input branch
    (input_branch) no command is named, since nothing is committed there: the error says that
    the review belongs in the input worktree."""
    from .recovered_tests import is_recovered_check
    checks = manifest.get("checks") if isinstance(manifest, dict) else None
    missing = {}
    for check in checks if isinstance(checks, list) else []:
        if isinstance(check, dict) and is_recovered_check(check):
            for node in check["test_nodes"]:
                if isinstance(node, str) and node.split("::", 1)[0] not in tracked:
                    missing.setdefault(node.split("::", 1)[0], []).append(str(check.get("name")))
    if not missing:
        return
    listed = "; ".join(name + " (check " + ", ".join(sorted(set(missing[name]))) + ")" for name in sorted(missing))
    start = ("The commit under review does not hold the recovered test files that the manifest's checks run: " + listed
             + ". A job runs from that commit, so these checks would have nothing to run. ")
    from .input_branch import is_input
    branch = _branch(root)
    if not is_input(branch):
        # The conversion writes and commits them on the run's input branch alone: a manifest that names them
        # belongs to that branch's worktree, and no command is given that would commit on this one.
        raise ValueError(start + "The checkout is on " + (branch or "no branch") + ", and the files a conversion "
                         "recovers are committed on the run's input branch alone: start the review with the path of "
                         "the input worktree that holds them (nanolize input-branch, or open_input_branch, names "
                         "it), or convert there again, or convert without recovery (--no-recover) for a manifest "
                         "that names no such check.")
    absent = sorted(name for name in missing if not (Path(root) / name).is_file())
    if absent:
        raise ValueError(start + "Not in the working tree either: " + ", ".join(absent) + ". The conversion writes them: "
                         "convert again (nanolize contract-propose, or propose_contract) and commit what its report "
                         "lists under recovered_files, or convert without recovery (--no-recover) for a manifest "
                         "that names no such check.")
    ignored = _uncommitted(root, sorted(missing))[1]
    raise ValueError(start + ("An ignore rule of the repository matches " + ", ".join(ignored)
                              + ", so Git lists nothing to commit for it. " if ignored else "")
                     + "Commit them, and nothing else, with: " + _commit_of(root, sorted(missing), ignored)["command"]
                     + " -- then start the review again.")


def convert_to(path, manifest, output_path, **options):
    """Convert ``manifest`` (convert, which takes ``options``) and write the new manifest to
    ``output_path``, which must not exist: the owner's manifest and any earlier proposal stay as
    they are. Returns the report with ``status`` and ``manifest_path``.

    The output path is looked at before anything is converted: a conversion writes the test
    files it recovered into the repository, and one that only then found its output taken left
    those files behind and lost the report that names them. Should the manifest still fail to
    be written (the path was taken in between), what the conversion wrote is put back."""
    import json
    import os

    target = Path(output_path)
    if os.path.lexists(target):
        raise FileExistsError("The output path exists already, and a manifest is never written over: " + str(target)
                              + "; nothing was converted or written")
    if not target.parent.is_dir():
        raise FileNotFoundError("The directory of the output path does not exist: " + str(target.parent)
                                + "; nothing was converted or written")
    undo = []
    result, report = convert(path, manifest, **options, _undo=undo)
    try:
        with open(target, "x", encoding="utf-8") as handle:  # exclusive: an existing manifest stays
            handle.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    except OSError:
        for call in undo:
            call()
        raise
    return {**report, "status": "written", "manifest_path": str(target)}


CARRY_TRUNCATED = "carry list"  # the key of a report's ``truncated`` for carried files; no capability id holds a space
CARRIED_LISTED = 2000  # the carried files a conversion's report names one by one; it counts the rest


OWNER_CHOICE, KEPT_BY_RULE, DATA_TABLE = "owner_choice", "kept_by_rule", "data_table"


def _kept(path, snapshot, keep, inputs, listed):
    """What a conversion is asked to keep as the original's (convert's ``keep``), and what the
    rule finds whether it was asked or not: ``{"files": {path: {"reason", "tokens", "note"}},
    "candidates", "hints", "source_tokens"}``.

    ``files``: for ``"auto"`` what keep_rule.survey keeps (kept_by_rule, the note its evidence);
    for a path every file of the snapshot at or below it that the manifest's ``carry`` takes (no
    test file, no link), with owner_choice. A file the rule keeps and a path names is the
    owner's. A path that names a hinted file, beside ``"auto"``, is the host's confirmation of
    the hint: kept by the rule, and the note says so. A path that matches nothing is refused: a
    typing error must not keep nothing without a word. A path at or below a Git submodule that is
    not fetched keeps nothing and is not refused: a note says that the submodule holds no file
    here and that its entry is kept in every candidate anyway; a folder that holds one keeps the
    files beside it, with a note that names the submodules. ``listed`` (the manifest's own ``carry``)
    is already carried and is not named again. Tokens are the size measurement's; a file it
    does not count (a binary, a document) is carried with none.

    ``inputs``: the paths the preparation recipes declare they build from, one list for each
    recipe or a flat list for one (keep_rule.recipe_groups reads them as the job reads a
    recipe's inputs). ``notes``: what a host passes on, in sentences: where the rule could not
    judge compiled code (an input that is no path or names nothing, device source that no recipe
    declares, a tree it could not read in its time) and which files below a named folder were
    not kept because they are tests."""
    import time

    from . import keep_rule
    from .capabilities import _source_inventory, _test_file
    from .repository import classify
    if keep is not None and (not isinstance(keep, (list, tuple)) or not keep or not all(
            isinstance(item, str) and item.strip() for item in keep)):
        raise ValueError("carry must be a list of \"auto\" and paths of the repository, with at least one of them")
    if inputs is not None and (not isinstance(inputs, (list, tuple)) or not all(
            isinstance(item, str) or isinstance(item, (list, tuple)) and all(isinstance(path, str) for path in item)
            for item in inputs)):
        raise ValueError("inputs must be the paths the preparation recipes declare they build from: a list of "
                         "paths, or a list with one list of paths for each recipe")
    root = Path(snapshot["root"])
    files, auto, notes = {}, any(item.strip() == "auto" for item in keep or ()), []
    try:
        from .code_size import measure_code_size
        measurement = measure_code_size(path, snapshot=snapshot, carried=sorted(listed))
        tokens = {name: entry["tokens"] for name, entry in measurement["inventory"].items()}
        try:
            # Asked for, the rule reads the whole tree however long it takes. Not asked for, it only lists
            # candidates, and a conversion does not wait on that longer than a review's start does.
            # In a project without Python source the code a compiler reads is the project's own: no candidates
            # of it (keep_rule.candidates asks the same of a plan's inventory).
            found = keep_rule.survey(root, tokens, inputs or (), deadline=None if auto else
                                     time.monotonic() + keep_rule.CANDIDATE_SECONDS,
                                     python=ecosystems.has_python([*tokens, *listed]))
        except TimeoutError:
            found = {"kept": {}, "candidates": [], "hints": {}, "notes": []}
            notes.append("What else could be kept was not listed: reading the tree for compiled and kernel code took "
                         "longer than %d seconds. Convert with carry=auto to have the rule read all of it."
                         % keep_rule.CANDIDATE_SECONDS)
    except ValueError:
        raise
    except Exception:  # no tokenizer here, or a tree that cannot be measured: nothing is found, and auto keeps nothing
        measurement, tokens, found = None, {}, {"kept": {}, "candidates": [], "hints": {}, "notes": []}
    # What the rule could not judge is said where the rule was asked for or given inputs to go by: to a
    # conversion that only lists candidates, each candidate's own hint says it.
    notes += found["notes"] if auto or inputs else []
    hinted = {name: library for library, names in found["hints"].items() for name in names}

    source = set(_source_inventory(snapshot))

    def test(name):
        """As the manifest's carry judges it (capabilities._carry): by its name, unless the plan's
        inventory holds it as production source (a script named test_*.sh that no test runner
        collects: _test_file), or as the snapshot found it (a file the project's own pytest
        configuration collects is a test whatever it is called); the seal freezes those. Before, the
        name alone refused here a file the plan's carry accepts, so a capability that owns one could
        not be kept as the original's through this option."""
        return (classify(name) == "test" and name not in source) or _test_file(name, snapshot)

    if auto:
        if measurement is None:
            raise ValueError("carry=auto needs the size measurement of the original, which could not be made here")
        files.update({name: {"reason": KEPT_BY_RULE, "tokens": entry["tokens"], "note": entry["evidence"]}
                      for name, entry in found["kept"].items()
                      if name not in listed and _ordinary_file(snapshot, root, name)})
    for item in keep or ():
        named = item.strip().rstrip("/")
        if named == "auto":
            continue
        if not named or Path(named).is_absolute() or ".." in Path(named).parts or "\x00" in named:
            raise ValueError("carry names paths of the repository, as they are written from its top: " + item)
        named = Path(named).as_posix()
        # A Git submodule is an entry of the commit and holds no file here (one that is not fetched: the
        # snapshot's ``submodules``). A path at or below one names nothing to keep, and a folder that holds
        # one keeps the files beside it: each is said, since every candidate keeps the entry anyway.
        pinned = sorted(snapshot.get("submodules") or ())
        inside = next((name for name in pinned if named == name or named.startswith(name + "/")), None)
        if inside is not None:
            notes.append("carry=%s names %s the Git submodule %s, which is not fetched and holds no file of this "
                         "repository, so there is nothing to keep by name. Every candidate and the delivery keep "
                         "the submodule's entry at the commit the original pins it at, whatever is selected."
                         % (named, "a path inside" if named != inside else "the path of", inside))
            continue
        holds = [name for name in pinned if name.startswith(named + "/")]
        if holds:
            notes.append("Below %s, %d Git %s not among the kept files (%s%s): a submodule that is not fetched "
                         "holds no file here. Each stays an entry of every candidate and of the delivery, at the "
                         "commit the original pins it at."
                         % (named, len(holds), "submodule is" if len(holds) == 1 else "submodules are",
                            ", ".join(holds[:5]), " ..." if len(holds) > 5 else ""))
        below = [name for name in sorted(snapshot["files"]) if (name == named or name.startswith(named + "/"))
                 and _ordinary_file(snapshot, root, name)]
        matched = [name for name in below if not test(name)]
        if matched and len(matched) < len(below):
            tests = [name for name in below if test(name)]
            notes.append("Below %s, %d %s not kept because nanolize takes %s for a test (by its name, or because "
                         "the project's pytest configuration collects it); the tests stay the verifier's: %s%s."
                         % (named, len(tests), "file was" if len(tests) == 1 else "files were",
                            "it" if len(tests) == 1 else "them", ", ".join(tests[:5]), " ..." if len(tests) > 5 else ""))
        if not matched and holds and not below:
            continue  # a folder of submodules alone: the note above says why nothing of it is kept
        if not matched:
            raise ValueError("carry names a path that matches no file of the original that can be carried: " + named
                             + " (a file or a folder of the repository, from its top; a test file is never carried)")
        for name in matched:
            if name in listed:
                continue
            if auto and name in hinted and files.get(name, {}).get("reason") != OWNER_CHOICE:
                files[name] = {"reason": KEPT_BY_RULE, "tokens": tokens.get(name, 0),
                               "note": "a file of the kernel library %s, which the host confirmed after the rule's hint" % hinted[name]}
            else:
                files[name] = {"reason": OWNER_CHOICE, "tokens": tokens.get(name, 0), "note": "carry=" + named}
    return {"files": files, "candidates": found["candidates"], "hints": found["hints"], "notes": notes, "tokens": tokens,
            "source_tokens": measurement["source_tokens"] if measurement else None,
            "source": {name for name, entry in measurement["inventory"].items() if entry["category"] == "source"}
            if measurement else set()}


def _beside_kept(manifest, declared, wanted):
    """What a host passes on about each capability this conversion declares kept (``declared``):
    the files under its paths that hold tokens, are no production source and no test, and are
    not carried (a data file the kept code reads, a build file in another language). A
    capability is kept as a whole by its source files, which is all a capability owns; no author
    writes a kept capability, so such a file is nobody's to write and is in no candidate unless
    its owner names it. Said, so that the owner can: the rule keeps compiled sources and build
    scripts in Python, and what else of a directory belongs to the kept code only its owner
    knows."""
    from .capabilities import _covers
    from .repository import classify
    carry, notes = set(manifest.get("carry") or []), []
    paths = {node["id"]: node.get("paths") or [] for node in manifest["capabilities"]}
    for entry in declared:
        beside = sorted(name for name, count in wanted["tokens"].items()
                        if count and name not in carry and name not in wanted["source"] and classify(name) != "test"
                        and any(_covers(selector, name) for selector in paths.get(entry["capability"], ())))
        if beside:
            notes.append("The capability %s is declared kept, and %d %s under its paths (%d tokens) %s no production "
                         "source and %s not kept: %s%s. No author writes a kept capability, so nothing writes %s: name "
                         "%s under carry= where the kept code needs %s."
                         % (entry["capability"], len(beside), "file" if len(beside) == 1 else "files",
                            sum(wanted["tokens"][name] for name in beside), "is" if len(beside) == 1 else "are",
                            "is" if len(beside) == 1 else "are", ", ".join(beside[:5]), " ..." if len(beside) > 5 else "",
                            *(("it",) * 3 if len(beside) == 1 else ("them",) * 3)))
    return notes


def _kept_capabilities(manifest, owned, wanted, inventory):
    """The ``carried_capabilities`` entries a conversion adds for what it was asked to keep
    (_kept): each capability of which a kept file is one and whose every file that holds
    anything is now under the manifest's ``carry`` (capabilities.left_to_write), unless its
    owner declared it already. Kept by the rule when every
    file of it that was asked for is the rule's, else by the owner's choice; the note is what
    the first of them went by, on one line."""
    from .capabilities import MAX_CARRY_NOTE, left_to_write
    carry = set(manifest.get("carry") or [])
    known = {entry.get("capability") for entry in manifest.get("carried_capabilities") or [] if isinstance(entry, dict)}
    found = []
    for name in sorted(owned):
        mine = [wanted["files"][path] for path in owned[name] if path in wanted["files"]]
        if not mine or name in known or left_to_write(owned[name], carry, inventory):
            continue
        ruled = all(entry["reason"] == KEPT_BY_RULE for entry in mine)
        first = next(entry for entry in mine if ruled or entry["reason"] == OWNER_CHOICE)
        note = " ".join(first["note"].split())[:MAX_CARRY_NOTE]
        found.append({"capability": name, "reason": KEPT_BY_RULE if ruled else OWNER_CHOICE, **({"note": note} if note else {})})
    return found


def _kept_summary(wanted, added, shares):
    """What a report's ``carried`` says of everything a conversion carries when its owner asked
    for files to be kept: ``share_of_source`` (percent of the original's production source
    tokens, the files the owner's own manifest carried before left out; None when the original
    could not be measured) and ``by_reason``: files and tokens for data_table (the pure data
    carried unasked), owner_choice and kept_by_rule, each only where it has files."""
    groups = {DATA_TABLE: [shares[name][0] for name in added]}
    for entry in wanted["files"].values():
        groups.setdefault(entry["reason"], []).append(entry["tokens"])
    source = sum(entry["tokens"] for name, entry in wanted["files"].items() if name in wanted["source"]) \
        + sum(shares[name][0] for name in added)
    return {"share_of_source": _percent(source, wanted["source_tokens"]) if wanted["source_tokens"] else None,
            "by_reason": {reason: {"files": len(counts), "tokens": sum(counts)}
                          for reason, counts in sorted(groups.items()) if counts}}


def _candidates(wanted, suggested, shares, owned, carry):
    """A report's ``carry_candidates``: what else of the repository could be carried, for the
    owner to decide. Each is ``{"paths", "files", "tokens", "kind", "by_rule", "capabilities",
    "hint"}``: the groups keep_rule.survey found that are not wholly carried now (device_kernel
    with ``by_rule`` true is what ``carry=auto`` would keep; compiled, processor_kernel and hinted
    are kept only by the owner's word), and after them the data tables that are not carried
    (data_table, one file each; ``suggested``). ``paths`` is what to type after ``carry=``;
    ``capabilities``: the capabilities that own a file of the group."""
    owners = {}
    for name, files in owned.items():
        for path in files:
            owners.setdefault(path, set()).add(name)

    carried, found = set(carry), []
    for group in wanted["candidates"]:
        if all(name in carried for name in group["members"]):
            continue  # kept already: by the rule that was asked for, or by a path of the owner's
        found.append({**{key: value for key, value in group.items() if key != "members"},
                      "capabilities": sorted({name for path in group["members"] for name in owners.get(path, ())})})
    found += [{"paths": [name], "files": 1, "tokens": shares[name][0], "kind": DATA_TABLE, "by_rule": False,
               "capabilities": sorted(owners.get(name, ())),
               "hint": "%s%% literal data: a table that is not carried unasked (code beside its data, or below "
                       "the share)" % _percent(shares[name][1], shares[name][0])} for name in suggested]
    return found


def _measured_tokens(path, snapshot, carried):
    """The source and configuration tokens of the original as a plan measures them, with the
    owner's own ``carried`` files left out as there: what a conversion's carried tokens are a share of.
    None when it cannot be measured."""
    try:
        from .code_size import measure_code_size
        return measure_code_size(path, snapshot=snapshot, carried=carried)["total_tokens"]
    except Exception:
        return None
