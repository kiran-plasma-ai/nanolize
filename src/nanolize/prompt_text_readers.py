# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Who reads each text that lives in the code: the declarations nanolize.prompt_texts decides by.

``READERS`` maps a file of the package to the places in it and what the texts there are. A place is

- ``"name"``: the function or class a text stands in, with the classes and functions around it, outermost
  first (``"Outer.inner"``); at the top of a module the name the text is assigned to (``"REJECTIONS"``), or
  ``"<module>"``. It also covers the functions inside it;
- ``"name:key"``: the texts of that place that are a value under this dictionary key;
- ``"name|first words"``: the texts of that place that begin with these words. Only this form is asked before
  what a text syntactically is, so it is how an exception's message that the code catches and hands to an
  agent is declared;
- ``"*"``: every other text of the file; for a file none of whose texts has a way to a model;
- ``"<source>"``: the file's whole source, where that is handed to an agent as a program.

The most specific declaration decides: first words, then key, then name, then a name around it, then ``"*"``.

A declaration is ``"<readers> <kind>"`` for a text a model is given to act on: the readers are roles of the
catalog joined by commas, or ``unknown`` where a text clearly instructs somebody and nobody found whom (it
is then listed as "reader unknown", never guessed); the kinds are prompt_texts.LISTED. Or it is one word for
a text that is listed for no role (prompt_texts.UNLISTED): ``status`` (it only reports a state or an
outcome), ``error`` (an exception's message or a log line), ``people`` (only a person reads it), ``code`` (no
reader's text). The comment beside a declaration says where the text is handed to its reader; a comment above
a row speaks of every row below it that has none of its own.

When a test refuses a new text ("has no declared reader"): find where its value goes, and add its place
here. When one refuses a declaration that "matches no text any more", there are three cases. The text was
reworded, put under another key or moved to another function: it is still handed to its reader, so change the
row until it matches the text again (the sentence names the texts that stand where it stood). The text is an
entry of the catalog now, or nothing says it any more: drop the row. The row never listed anything (its kind
is listed for nobody): drop it. Then run python scripts/sync_prompt_docs.py and read what changed on the page:
a line that left a role's list is a text that role is no longer shown.
"""

READERS = {
    "analysis.py": {
        # analysis.py inspect_repository, capabilities.py discover_capabilities: limitations of the answers their MCP
        # tools return
        "coverage_limitations": "host note",
        # analysis.py inspect_repository: review_hint of a candidate and limitations of the answer
        # mcp_server.inspect_repository returns
        "inspect_repository": "host note",
        "inspect_repository:reasons": "status",  # why a candidate is listed: what was measured of it
    },
    "assets/workflow.json": {
        # the Completion condition column of the workflow table generated into the simplify-code skill, which a host
        # reads; cli_workflow.py prints the file
        "stages:condition": "host prompt part",
        # only the generated table of the Chinese README and the output of the workflow command (cli_workflow.py)
        # hold it
        "stages:condition_zh": "people",
    },
    "author_selfcheck.py": {
        # author_selfcheck.py install writes it as .nanolize-rewrite/selfcheck.py, which an author runs
        "SCRIPT": "author program",
        # author_selfcheck.py install writes it as .nanolize-rewrite/selfcheck.py of a Node selection, which an
        # author runs
        "SCRIPT_NODE": "author program",
        # a part of both programs that author_selfcheck.py install writes as .nanolize-rewrite/selfcheck.py
        "UNDELIVERED": "author program",
    },
    "benchmark_idioms.json": {
        "<file>:about": "code",  # the table's own description: performance_discovery.py _table does not read the key
        # a regular expression of an idiom, which performance_discovery.py _table compiles: the one that finds a
        # task's name below the line that matched
        "idioms:below": "code",
        "idioms:pattern": "code",  # a regular expression of an idiom, which performance_discovery.py _table compiles
        # performance_discovery.py _idiomatic makes it the reason of a candidate of discover_performance_claims,
        # which says what was found, as the reason of a line of a Python file does (_measured)
        "idioms:reason": "status",
        # the one reason of the table that tells its reader what to do (read the program's usage), and so a next
        # step wherever it stands: mcp_server.py discover_performance_claims hands the candidates, each with its
        # reason, to the host
        "idioms|a mode or an option of the program that is named for measuring": "host next step",
    },
    "capabilities.py": {
        # the note owner_keeps writes into the manifest for a capability its owner kept as the original's on the
        # review's page: read with the manifest's other notes (a job's status, a delivery's result)
        "OWNER_KEEPS_NOTE": "status",
        # leaf_coverage.py: the reason in the detail of a coverage finding for a leaf that is kept as the original's
        # because the selected scope needs it
        "SCOPE_EXEMPTION": "status",
        # execution.py _require_readable puts it into SelectionUnreadable, which execution_server.py returns as a
        # refused Submit's detail
        "USES": "host refusal",
        # capabilities.py discover_capabilities: reason of an import_risks entry of the answer
        # mcp_server.discover_capabilities returns
        "_evidence": "host note",
        # capabilities.py _plan_from_inventory: limitations and selection.reason of the plan
        # mcp_server.plan_capabilities returns
        "_plan_from_inventory": "host note",
        # capabilities.py discover_capabilities: reason of an import_risks or smoke_hints entry of the answer
        # mcp_server.discover_capabilities returns
        "_static_evidence": "host note",
        # capabilities.py discover_capabilities: limitations of the answer mcp_server.discover_capabilities returns
        "discover_capabilities": "host note",
        # capabilities.py discover_capabilities: next_step of the answer mcp_server.discover_capabilities returns
        "discover_capabilities:next_step": "host next step",
        "listed_selected_said": "status",  # the message of a job's queued event (execution.py submit)
        # execution_server.py start_execution_review: inventory_notes of the receipt; capability_verification.py: a
        # report's limitations
        "unused_lines": "host note",
    },
    "capability_verification.py": {
        # capture_capability_baseline and verify_capability_scope return it as limitations; mcp_server.py tools of
        # those names hand the result to the host
        "LIMITATIONS": "host note",
        # limitations of evidence_summary in verify_capability_scope's report; mcp_server.py verify_capability_scope
        # returns it
        "_evidence_summary": "host note",
        # issue detail that says what to do first, in the issues capture_capability_baseline and
        # verify_capability_scope return (mcp_server.py)
        "_test_inventory_changes": "host next step",
        # an issue's detail: what the checks changed (said where a capture observes; capture_capability_baseline calls it)
        "_observe": "status",
        # issue details of the comparison's report: what changed or was incomplete
        "verify_capability_scope": "status",
        # limitations of verify_capability_scope's report; mcp_server.py verify_capability_scope returns it
        # (standalone_repair.verify_and_repair)
        "verify_capability_scope:limitations": "host note",
    },
    "carried_joins.py": {
        # job_tools/joins.py delivered puts it into a delivery's result (carried_joins.guards), which execution.py
        # status returns to a host
        "GUARDS": "host note",
        "NODE_GUARDS": "host note",
        # job_tools/joins.py delivered puts it into a delivery's result (compile_options.note), which execution.py
        # status returns to a host
        "OPTIONS_NOTE": "host note",
    },
    "case_reports.py": {
        # execution.py _require_behavior_baseline raises it; job_tools/freeze.py baseline_problems, usability:
        # capture_baseline's problems
        "cut_said": "controller,host next step",
    },
    "check_executor.py": {
        # public_reason, a class attribute that no code reads: a short reason for a public record
        "CheckExecutorUnavailable": "status",
        "NoGpuHere": "status",
        "NodeKindMoved.__init__": "error",  # the message of the exception
        "SlurmExecutor": "error",  # messages of the exceptions that a batch which did not run raises
        "SlurmExecutor._batch.written": "code",  # the program a batch script starts on its node
        # the reason of a node move kept in the job's check-executor state (node_moves)
        "SlurmExecutor._move": "status",
        # the reason of where a job's checks run, kept in the job's check-executor state and said in its events
        "detect": "status",
        # execution_server.py start_execution_review returns the notes' detail as check_notes of the receipt
        # (mcp_server tool)
        "interpreter_notes": "host note",
        "move_local": "status",  # the reason kept in the job's check-executor state
        "reach": "status",  # the reason in the detail of doctor.task_doctor's check_scheduler item: what was found
        "resolved.here": "error",  # the message of the NoGpuHere that is raised
        "starved": "error",  # the message of the CheckExecutorUnavailable that the caller raises
    },
    "check_sandbox.py": {
        # written to the terminal's standard error once for each answer: how a machine without a sandbox program
        # lends a directory to a check
        "_said": "people",
        "_usable": "people",  # written to the terminal's standard error once per process
    },
    "check_scope.py": {
        # mcp_server.py _audit_answer returns them as limitations of the audit_check_scope tool's answer
        "LIMITATIONS": "host note",
        "inspect_check_scope": "status",  # the detail of an issue of the audit: what was found
    },
    "check_trial.py": {
        # check_trial.py begin: next_step of the answer of a call that finds a trial of the same request running
        # (mcp_server capture_capability_baseline, trial)
        "ALREADY": "host next step",
        # check_trial.py tree_changes: detail of the tree_changes of the trial's record where a check changed the tree
        # it ran in: what a job's capture does for such a change and how to mend the check (mcp_server
        # capture_capability_baseline, trial)
        "ENDS_CAPTURE": "host next step",
        # check_trial.py carried_imports: guards, which job_tools/deliver.py _carried_imports puts in the job's
        # result (execution_job_status)
        "GUARDS": "host note",
        # check_trial.py _answer: next_step of the answer for a trial whose worker ended without a record
        # (mcp_server capture_capability_baseline, trial)
        "INTERRUPTED": "host next step",
        # check_trial.py _answer, begin: next_step of the answer for a trial that still runs (mcp_server
        # capture_capability_baseline, trial)
        "READ_ON": "host next step",
        # check_trial.py without_python: the note of the summary that run returns (mcp_server
        # capture_capability_baseline, trial)
        "WITHOUT_PYTHON": "host note",
        "_PROBE": "code",  # the program of an import probe
        "_measured": "code",  # the program that runs one item of a trial in a process of its own
        "_on_node": "status",  # the message of why a batch of the trial did not run, in the trial's record
        # check_trial.py _reduced raises it and run keeps it as the message of the record's scope (not_made): why no
        # job of the plan passes its seal, which the trial's answer gives the host (mcp_server
        # capture_capability_baseline, trial)
        "_unsealed": "host note",
        "run": "status",  # messages of what became of the trial's batches, in the trial's record
        # check_trial.py run returns them as limitations of the trial's record (mcp_server
        # capture_capability_baseline, trial)
        "run:limitations": "host note",
    },
    "check_worker.py": {
        "_serve_one": "code",  # the program that runs one request on the node
        # a batch's answer that check_executor raises as the message of CheckExecutorUnavailable
        "_serve_one:failed": "error",
    },
    "cli.py": {
        # the command line: help, and what a command prints on a terminal; no text of it is put into a prompt or a
        # payload
        "*": "people",
    },
    "cli_workflow.py": {
        "BACKGROUND_HELP": "people",  # command-line help
        "REQUEST_ID_HELP": "people",  # command-line help
        # cli_workflow.py: next_step of the answer of the bind_understanding tool (mcp_server.bind_understanding
        # returns it)
        "bind_understanding_artifacts": "host next step",
    },
    "code_size.py": {
        # code_size.py unmeasured_refusal and unmeasured_files end with it where a file that cannot be measured is a
        # symbolic link: what its owner does with a link, in a refused Submit's detail, in submit_refusals of a
        # review's receipt and in the ways out of mcp_server.plan_capabilities' answer
        "LINK_WAY_OUT": "host next step",
        # a measurement's warning: token_count.py render prints it for an author; capabilities.py adds it to a plan's
        # warnings for a host
        "measure_code_size": "author,host note",
        # code_size.py unmeasured_files: consequence of unmeasured_files in the answer mcp_server.plan_capabilities
        # returns
        "unmeasured_files:consequence": "host note",
        # code_size.py unmeasured_files: ways_out of unmeasured_files in the answer mcp_server.plan_capabilities
        # returns
        "unmeasured_files:ways_out": "host next step",
        # execution.py _require_measurable raises it as the refusal of a Submit; execution_server.py _known_refusals
        # puts it first into submit_refusals of start_execution_review's receipt
        "unmeasured_refusal": "host refusal",
    },
    "codegraph_tool.py": {
        # codegraph_tool.py _unavailable puts it in next_step of an unavailable answer; mcp_server.py
        # prepare_codegraph or build_code_index returns it
        "BUILD_NEXT_STEP": "host next step",
        "INCOMPLETE_NEXT_STEP": "host next step",
        "PREPARE_NEXT_STEP": "host next step",
        "SOURCE_NEXT_STEP": "host next step",
        "DUMP_TABLES": "code",  # column names and ORDER BY lists of the index dump
        # codegraph_tool.py prepare_codegraph: detail of an unavailable answer with the remedy; the tool's
        # description tells a host to pass a detail on
        "NOT_PRIVATE": "host next step",
        # codegraph_tool.py build_code_index adds it to the warnings of a ready answer, which mcp_server.py
        # build_code_index returns
        "REVIEW_REFUSED": "host note",
        # codegraph_tool.py _answer: warnings of a ready answer; mcp_server.py build_code_index returns it and its
        # description says to pass them on
        "_answer": "host note",
        # the detail of an answer that says why the call did not do what was asked (the index was not built); the
        # host reads it with the answer's next_step
        "_build": "host refusal",
        "build_code_index": "host refusal",
        # a _Failed's detail that _build catches into the detail of build_code_index's answer (reason no_local_disk);
        # it says what helps: set TMPDIR
        "_build|No directory on a local disk to build in": "host next step",
        # the detail of an answer that says why the call did not do what was asked (the tool is unavailable); the
        # host reads it with the answer's next_step
        "_bundle_fault": "host refusal",
        "prepare_codegraph": "host refusal",
        "_contents": "code",  # SQL queries
        "_copy": "code",  # the attributes file written into the copy's Git directory
        # limitations of the installation receipt that codegraph_tool.py prepare_codegraph returns; mcp_server.py
        # prepare_codegraph hands it to the host
        "_install": "host note",
        # joined into the detail of build_code_index's unavailable answer (_build: passed over, looked at) with what
        # to do about the directory
        "_local_bases": "host next step",
        "_one_file": "code",  # an SQL query
        # the detail of an answer that says why the call did not do what was asked (the tool is unavailable: the end
        # of NOT_PRIVATE's detail); the host reads it with the answer's next_step
        "_shared": "host refusal",
        # the detail of an answer that says why the call did not do what was asked (the index is unavailable); the
        # host reads it with the answer's next_step
        "_status_gate": "host refusal",
        # codegraph_tool.py prepare_codegraph: detail of an unavailable answer that ends with the remedy;
        # mcp_server.py prepare_codegraph returns it
        "prepare_codegraph|{tools} lies in ": "host next step",
    },
    "codex_boundary.py": {
        # codex_boundary.py pause joins the two texts of a kind of place into what a paused job's record says where
        # the Codex program is closed to the job's own sessions: which kind of place closes it, and what mends that
        # (execution.py _trial_pause, _worker); a host reads it with execution_job_status
        "CLOSED": "host next step",
        # joined into the message of the RunnerUnconfined that at_job_start raises, which is what a paused job's
        # record begins with (codex_boundary.py pause starts with the exception's words; execution.py _trial_pause,
        # _worker) and what refuses a call by hand (job_debug.py _proven): why the job's Codex sessions are not
        # started; a host reads it with execution_job_status
        "REASONS": "host refusal",
        "_SCRIPT": "code",  # a shell snippet the sandbox proof runs
        # the message of the event of a proof that passed (at_job_start's own tell, which writes a job's event).
        # Each event of the function is declared by its first words: the rule of form does not know that tell
        "at_job_start|The job's Codex sessions are kept out of its state": "status",
        # the message of the RunnerUnconfined of a proof that failed, before its reasons (REASONS): the first words
        # of what a paused job's record says (codex_boundary.py pause; execution.py _trial_pause, _worker) and of
        # what refuses a call by hand (job_debug.py _proven); a host reads it with execution_job_status
        "at_job_start|The job's Codex sessions cannot be started as nanolize confines them": "host refusal",
        # the message of the RunnerUnconfined of a proof that could not be made: the first words of what a paused
        # job's record says, as those of a proof that failed
        "at_job_start|The proof that the job's Codex sessions are kept out of its state could not": "host refusal",
        # the event of a proof that passed where the account's home lies in a temporary directory, which stays open
        # to the job's Codex sessions (the code temporary_directory_open): what to mind, and what closes it; a host
        # follows a job by its events (execution_job_status)
        "at_job_start|This account's home directory lies in a temporary directory": "host note",
        # what a paused job's record says, behind the exception's own words, of how to go on where the proof of its
        # Codex sessions failed (execution.py _trial_pause, _worker); a host reads it with execution_job_status.
        # With by_hand, the message that refuses a call by hand of a job tool (job_debug.py _proven)
        "pause": "host next step",
    },
    "compiled/__init__.py": {
        # the message of the ValueError for a name of --only that no case can have: compiled/__init__.py main catches
        # it and prints it on standard error behind "nanolize.compiled: ", where a designer's session reads it of its
        # draft command (.nanolize/run_designed.sh) and a host of the command it tries a build shell with. Declared
        # by its first words: the rule of form takes an exception's message for an error
        "_parsed|a case is named by letters, digits and underscores": "test_designer,host refusal",
        "_parser": "people",  # command-line help of the command (python -m nanolize.compiled)
        # compiled/__init__.py main writes it to standard error: what became of a build or of a run. A designer's
        # session reads it when it builds and runs a draft with .nanolize/run_designed.sh (leaf_test_design.py
        # _draft_script starts this command in its workspace), a host when it tries a build shell with the command
        # (skills/nanolize-run/references/build-shells.md); a person and a test read the same
        "main": "test_designer,host feedback",
    },
    "compiled/common.py": {
        "_LIMIT": "code",  # the shell line behind which every program of a build is started (limited)
        # the message of the ValueError for a path that is absolute or leads out of the tree. Said of a designed
        # file's path (_parsed of compiled/__init__.py), main catches it and prints it on standard error behind
        # "nanolize.compiled: ", where a designer's session reads it of its draft command (.nanolize/run_designed.sh)
        # and a host of the command it tries a build shell with; said of a path of a build shell it is a manifest's
        # error like any other. Declared by its first words: the rule of form takes an exception's message for an
        # error
        "relative|{what} must stay inside the tree": "test_designer,host refusal",
    },
    "compiled/cpp.py": {
        "_LAUNCH": "code",  # CMake code at the end of the verifier's project (_shell_project)
        # what a file of a tree names of the verifier's machinery (reach): test_machinery.py compiled returns the
        # words, verification.py machinery_issue names them as the file's kinds in the detail of the issue
        # test_machinery_referenced, which the verify tools return (mcp_server.py) and repair_policy.py _defect tells
        # the candidate's author as feedback.json candidate_defects[].detail
        "_REACH": "author,host note",
        "_REACH_BUILD": "author,host note",
        "_READER": "code",  # the program that asks nm what a built program defines, given to the interpreter
        "_SEAL_TEXT": "code",  # the macros and words a unit writes down before and after a designed file
        # why the verifier refuses the program of a build: the word of the place "the build shell" of the failed
        # build (_refused); of _build_cmake also the last words of a build that ended without its program, kept as
        # build.said. compiled/__init__.py main prints a failed build's places on standard error (a designer's draft
        # command, a host that tries a shell); of a job's check verification.py _not_built keeps the places and the
        # last words (build, stderr), leaf_test_design.py _unbuilt tells the places to the file's designer under
        # build_failed_on_original (_build_note; performance.py explained, with the last words, for a benchmark
        # file), and _probe_once and a trial's record (check_trial.py brief) tell them to the host. No author is
        # told a place's word (verification.py _build_errors)
        "_build_cmake": "test_designer,host refusal",
        "_held": "test_designer,host refusal",
        "_launched": "test_designer,host refusal",
        "_linked": "test_designer,host refusal",
        "_own": "test_designer,host refusal",
        # the message of a ValueError of build for the designed file a command names: its path holds a quotation
        # mark or a line break (raised where the file's unit is written, _unit), or no such file is in the tree.
        # compiled/__init__.py main catches it and prints it on standard error behind "nanolize.compiled: ", where a
        # designer's session reads it of its draft command (.nanolize/run_designed.sh) and a host of the command it
        # tries a build shell with. Declared by its first words: the rule of form takes an exception's message for
        # an error
        "_included|a path that holds a quotation mark or a line break": "test_designer,host refusal",
        "build|the designed file {file} is not in the tree": "test_designer,host refusal",
        # the name under which a place in the lines the verifier's unit writes around a designed file is told (the
        # file of such a place, in the place of the build directory's own word), read as _own's
        "_result": "test_designer,host refusal",
        # the text of the verifier's CMake project, written below the build directory (shell/CMakeLists.txt): for a
        # designer's draft build that directory lies in its workspace (.nanolize-compiled), where the session can
        # read the file
        "_shell_project": "code",
        # the message of the project's own error for a target of the shell that the tree does not define: CMake
        # prints it, and _build_cmake makes it the word of a place at the build shell, read as _own's
        "_shell_project|the build shell names the target": "test_designer,host refusal",
        # the lines of the verifier's unit of a designed file, written below the build directory (units/): for a
        # designer's draft build in its workspace, where the session can read the file
        "_unit": "code",
        # the compiler's word where the verifier's header was taken before a unit began: the word of a place of the
        # failed build, read as _own's
        "_unit|#error \"the verifier's header was taken": "test_designer,host refusal",
    },
    "compiled/go.py": {
        # what a file of a tree names of the verifier's machinery (reach): test_machinery.py compiled returns the
        # words, verification.py machinery_issue names them as the file's kinds in the detail of the issue
        # test_machinery_referenced, which the verify tools return (mcp_server.py) and repair_policy.py _defect tells
        # the candidate's author as feedback.json candidate_defects[].detail
        "_REACH": "author,host note",
        "_REACH_BUILD": "author,host note",
        # Go source the build writes below its directory for the compiler: the slowdown's factor (a slowed build
        # alone), the file that arms a test binary, the program's main. A designer's draft build writes the last two
        # into its workspace (.nanolize-compiled), where the session can read them
        "_built": "code",
        # what a build says of a designed file that cannot be read or has no package clause: its last words
        # (build.said of a job's check, which performance.py explained tells a benchmark file's designer and a report
        # the host) and the word of the place at that file, which compiled/__init__.py main prints for a designer's
        # draft command and leaf_test_design.py _unbuilt tells the file's designer (_build_note)
        "_built:word": "test_designer,host refusal",
        "_built|%s has no package clause": "test_designer,host refusal",
        "_built|The designed file %s cannot be read": "test_designer,host refusal",
        "_go_mod": "code",  # the go.mod of the verifier's shell module, written below the build directory
    },
    "compiled/rust.py": {
        # why a knockout or a slowdown leaves a function or a file as it is: the reason of an entry of left, which
        # knock returns and build writes into knocked.json and slowed.json beside the program of a changed build
        # (the verifier's build directory), and by whose first words units says why a file is unslowable; no session
        # is given it
        "CLOSURE": "status",
        "HANDLER": "status",
        "IN_MACRO": "status",
        "IN_PATTERN": "status",
        "LINKED": "status",
        "NAKED": "status",
        "NOT_INDEXED": "status",
        "NO_FUNCTION": "status",
        "_marked": "status",
        "GUARD": "code",  # the statement a knockout puts where a function's body starts
        "SLOW": "code",  # the statement a slowdown puts where a function's body starts
        # what a file of a tree names of the verifier's machinery (reach): test_machinery.py compiled returns the
        # words, verification.py machinery_issue names them as the file's kinds in the detail of the issue
        # test_machinery_referenced, which the verify tools return (mcp_server.py) and repair_policy.py _defect tells
        # the candidate's author as feedback.json candidate_defects[].detail
        "_REACH": "author,host note",
        "_REACH_BUILD": "author,host note",
        # the first line of the cargo configuration a build is given of the tree's own (config.toml below the build
        # directory): for a designer's draft build in its workspace (.nanolize-compiled), where the session can read
        # the file
        "_configuration": "code",
        # the lines of the main.rs of the verifier's shell package, written below the build directory: for a
        # designer's draft build in its workspace, where the session can read the file
        "_main": "code",
        # the word of a place of a failed build: _places says it where the program takes a designed file's list (the
        # place is that file), _touched of the verifier's own sources that the tree's build wrote (the place is the
        # build shell). compiled/__init__.py main prints a failed build's places on standard error (a designer's
        # draft command, a host that tries a shell); of a job's check verification.py _not_built keeps them
        # (build.places, stderr), leaf_test_design.py _unbuilt tells them to the file's designer under
        # build_failed_on_original (_build_note), and _probe_once and a trial's record (check_trial.py brief) tell
        # them to the host. No author is told a place's word (verification.py _build_errors)
        "_places": "test_designer,host refusal",
        # what a build says of a designed file that is not in the tree: the word of the place at that file, which
        # compiled/__init__.py main prints for a designer's draft command that names a wrong path, and the build's
        # last words (build.said of a job's check)
        "build:word": "test_designer,host refusal",
        "build|no such designed file": "test_designer,host refusal",
        "_touched": "test_designer,host refusal",
        # a part of the message of the ValueError that check_tree raises for a build shell whose crate has no library
        # a program is built against (compiled/__init__.py shells; capabilities.py _build_shells says it of the
        # manifest)
        "_unlinkable": "error",
    },
    "delivery_lacks.py": {
        # delivery_lacks.py _compared: a note of lacks in a delivery's result (job_tools/deliver.py _lacks), read
        # with a job's status
        "HARDWARE_NOTE": "host note",
        "NODE_NOTE": "host note",
        "NOTE": "host note",
        "OTHER_NOTE": "host note",
        # delivery_lacks.py not_computed: the note of lacks in a delivery's result (job_tools/deliver.py _lacks);
        # also in the event
        "REASONS": "host note",
        "_not_compared": "status",  # part of the sentence of a job's event (job_tools/deliver.py _lacks)
        # delivery_lacks.py not_computed: the note of lacks in a delivery's result (job_tools/deliver.py _lacks)
        "not_computed": "host note",
        "said": "status",  # the sentence of a job's event (job_tools/deliver.py _lacks)
    },
    "dependencies.py": {
        "_WHY": "error",  # a part of the sentence of _unlendable, which is only ever an exception's message
        # only ever an exception's message: the ValueError of listed, and Refused of lendable for a check that is not
        # started
        "_unlendable": "error",
    },
    "design_static.py": {
        # leaf_test_design.py design_tests writes design_static.script() at SCRIPT into every designer's workspace
        # (_run's files)
        "<source>": "test_designer program",
        # design_static.py scenario_reasons names it as a reason; leaf_test_design.py _scenario_reasons, then the
        # designer's feedback
        "AFTER_TEST": "test_designer refusal",
        "WRONG_NAME": "test_designer refusal",
        # no code gives it to a reader: the designer's prompt takes the catalog's copy (test_designer.forbidden_calls,
        # which prompt_views.program_copies holds equal to it); it stands in the program's source, which a designer
        # is handed whole (<source>)
        "FORBIDDEN_CALLS_TEXT": "code",
        # design_static.py main prints it after a performance file's verdict: what the program does not check
        "PERFORMANCE_UNCHECKED": "test_designer note",
        # what is wrong with a bench_ function: form_reasons names it; the program prints it and leaf_test_design.py
        # _performance_reasons returns it as feedback
        "benchmark_functions": "test_designer refusal",
        # design_static.py main prints it; leaf_test_design.py _performance_reasons puts it into the designer's
        # feedback
        "description_reasons": "test_designer refusal",
        "form_reasons": "test_designer refusal",
        # design_static.py main prints it for the designer that runs the program on its drafts: the verdict and what
        # it does not cover
        "main": "test_designer feedback",
        # design_static.py main prints it for a designer that runs the program without a file
        "main|usage: python %s FILE": "test_designer note",
        # design_static.py main prints report's lines; a designer runs the program on its drafts
        # (test_designer.prompt tells it to)
        "report": "test_designer refusal",
        # design_static.py main prints report's lines; a designer runs the program on its drafts in its workspace
        "report|(the form of a performance file": "test_designer note",
        # what is wrong with a scenario_ function: scenario_reasons names it after invalid_scenario_function (the
        # designer's feedback), and report says it of a function the harness takes out of the file
        "scenario_functions": "test_designer refusal",
        # design_static.py scenario_reasons returns it; leaf_test_design.py _scenario_reasons, then design_tests.ask:
        # the designer's feedback
        "scenario_reasons": "test_designer refusal",
    },
    "design_static_es.py": {
        # leaf_test_design.py design_tests writes design_static_es.script() at SCRIPT into the workspace of a
        # designer of vitest files
        "<source>": "test_designer program",
        # no code gives it to a reader: the prompt of a design of vitest files takes the catalog's copy
        # (test_designer.vitest.forbidden_calls, which prompt_views.program_copies holds equal to it); it stands in
        # the program's source, which a designer is handed whole (<source>)
        "FORBIDDEN_CALLS_TEXT": "code",
        # design_static_es.py script puts it in the place of the module's head in the program a designer of vitest
        # files is handed: what the program is and how it is run
        "PROGRAM_HEAD": "test_designer note",
        # design_static_es.py uses; leaf_test_design.py _es_contract_reasons names it after
        # outside_external_contract: the designer's feedback
        "UNPLACED": "test_designer refusal",
        # a name of private_name, for an export that the reader could not give (one written with a backslash):
        # static_reasons lists it (_private_names); the program prints the reason with its names and
        # leaf_test_design.py puts it into the designer's feedback
        "UNREAD_NAME": "test_designer refusal",
        # what _scan writes behind a name that a file uses in a way that is no plain call (kept as a value, called
        # indirectly or optionally, read with brackets, an inline snapshot without its value): static_reasons lists
        # it under forbidden_call; the program prints the reason with its names and leaf_test_design.py puts it into
        # the designer's feedback
        "_scan": "test_designer refusal",
        # what _target writes behind an import by an absolute path that is no file of the project: uses returns it,
        # and leaf_test_design.py _es_contract_reasons names it after outside_external_contract (the designer's
        # feedback)
        "_target": "test_designer refusal",
        # design_static_es.py main prints it for the designer that runs the program on its drafts: the verdict and
        # what it does not cover
        "main": "test_designer feedback",
        # design_static_es.py main prints it for a designer that runs the program without a file
        "main|usage: python3 %s FILE": "test_designer note",
        # design_static_es.py main prints report's lines; a designer of vitest files runs the program on its drafts
        "report": "test_designer refusal",
        # design_static_es.py main prints it: what the program cannot decide and the harness can
        "report|(not decided here:": "test_designer note",
        # design_static_es.py main prints it last of a benchmark file it read: what the harness holds such a file
        # to and the program does not check
        "report|(not checked here, of a benchmark file:": "test_designer note",
        # a name of forbidden_import, for an import or a require of a name only a run knows: the program prints the
        # reason with its names and leaf_test_design.py puts it into the designer's feedback
        "static_reasons": "test_designer refusal",
        # leaf_test_design.py _es_contract_reasons names it after outside_external_contract; design_tests.ask: the
        # designer's feedback
        "uses": "test_designer refusal",
    },
    "doctor.py": {
        "task_doctor": "status",  # the detail of an item of the task_doctor tool's result: what was found
        # doctor.py task_doctor: the action of an item of the result the task_doctor tool returns
        # (mcp_server.task_doctor)
        "task_doctor:action": "host next step",
        # doctor.py task_doctor: the limitations of the answer the task_doctor tool returns (mcp_server.py
        # task_doctor)
        "task_doctor:limitations": "host note",
        # doctor.py task_doctor: the detail of the inventory item of the task_doctor tool's answer, which says what
        # to do
        "task_doctor|Review inventory warnings before freezing": "host next step",
        # doctor.py task_doctor: joined into that detail for a link without a fingerprint at a name the verifier
        # keeps in every candidate
        "task_doctor|A job's candidates hold": "host next step",
    },
    "ecosystems.json": {
        "<file>": "code",  # the table's own description: ecosystems.py does not read the key about
        # a word of the command that runs one designed Jest file: the pattern Jest is given for its test files
        "ecosystems.node.designed_alternatives:argv": "code",
    },
    "effort.py": {
        "_NOT_COPIED": "error",  # the message of the TaskSnapshotUnsupported exception _followed raises
        # the detail of a run's record: which evidence of the solver's answer did not hold
        "_evidence_fault": "status",
        "_judge": "status",  # the detail of a run's sealed record
        "_run": "status",  # the detail of a run's sealed record
        "_too_much": "error",  # the message of the TaskSnapshotUnsupported exception _files raises
    },
    "effort_check.py": {
        "*": "judge note",  # what that launcher prints when the judge's session runs a check with it
        # effort.py _acceptance_launcher: the file's text is written into a judge's workspace as the launcher of the
        # acceptance checks
        "<source>": "judge program",
    },
    "effort_cli.py": {
        # the command line of the task-effort study: help of its options and what a command prints on a terminal; no
        # text of it goes into a prompt
        "*": "people",
    },
    "effort_grading.py": {
        "_WORKER": "code",  # an embedded Python program (the argument of python -c)
        # the evidence and reason of the verdict a program records when it runs the checks; no judging agent is called
        "_worker": "status",
    },
    "effort_runner.py": {
        "_ENVIRONMENT": "code",  # names of environment variables
        # strategies/controller.py _refused and parse (_check): the schema check's finding, quoted in the
        # controller's correction and a dropped call's reason; a host reads it in the decision's record (job_debug.py
        # describe, the job_state tool) or in the journal (job_tools/history.py view)
        "_validate|Result array contains duplicate items": "controller,host refusal",
        "_validate|Result array length is outside": "controller,host refusal",
        "_validate|Result contains unknown fields": "controller,host refusal",
        "_validate|Result does not match any permitted": "controller,host refusal",
        "_validate|Result has an unexpected JSON type": "controller,host refusal",
        "_validate|Result is missing required fields": "controller,host refusal",
        "_validate|Result is outside the permitted values": "controller,host refusal",
        "_validate|Result number is outside the permitted": "controller,host refusal",
        "_validate|Result string does not match its": "controller,host refusal",
        "_validate|Result string length is outside": "controller,host refusal",
    },
    "effort_schema.py": {
        "_ANSWER": "code",  # a part of a regular expression
        "_OLD_SUITE": "error",  # the message of the ValueError _task_suite raises for a suite of the old format
        "_SUPPLIED": "error",  # joined into what _input_not_supplied returns for the ValueError of _task_suite
        # returned into the message of the ValueError _task_suite raises for a refused design
        "_answer_field_demanded": "error",
        "_hidden_check_named": "error",
        "_input_not_supplied": "error",
    },
    "effort_study.py": {
        # the limitations of a study's report (report.json), read by the person who ran the study
        "LIMITATIONS": "people",
        # what a person changed, as the terminal line on replaced settings (effort_cli.run) and a refusal name it
        "_CALLED": "people",
        "_NOTES": "people",  # the notes beside a comparison in the report as text for a terminal (render)
        "_REFUSED": "people",  # a sentence of a stop's detail, printed on the terminal
        # the detail of a stop, which task-effort-measure prints on the terminal (Stopped: ...)
        "_budget_stop": "people",
        "_designed": "people",
        "_measure_side": "people",
        "_deniable": "error",  # what a path is, in the message of the ValueError that refuses it
        "_first_failure": "people",  # a sentence of a stop's detail, printed on the terminal
        "_measure_locked": "error",  # what a path is, handed to _deniable for the message of its ValueError
        "_reading": "people",  # a line of the report as text for a terminal (render)
        "_settings": "error",  # parts of the message of the ValueError that refuses other settings
        "_stopped": "people",  # the detail of a stop, which task-effort-measure prints on the terminal (Stopped: ...)
        "_uncounted": "people",  # a part of a stop's detail, printed on the terminal
        "render": "people",  # the report as text for a terminal
    },
    "es_bench.py": {
        # the test file of one run of a benchmark file under Jest: es_bench.py place writes it (runner_text) into the
        # tree that is measured and remove takes it out after the run; the test runner starts it, no session is
        # given it
        "_JEST": "code",
        "_VITEST": "code",  # the same under vitest
        # no code of the package calls check_file (the module's own tests do): its sentences are handed to nobody.
        # What is wrong with a benchmark file of an ES module is said to its designer through functions
        "check_file": "code",
        # what is wrong with a bench_ function of an ES module: es_benchmarks.py Node.benchmarks returns it,
        # leaf_test_design.py _performance_reasons names it after the code invalid_benchmark_function in the reasons
        # of a refused file, and design_tests.ask gives them to the next designer as feedback
        "functions": "test_designer refusal",
    },
    "es_contract.py": {
        "BUILTIN": "code",  # the names of Node's own modules
        # an interface entry of the manifest a conversion writes, which the host is told to review: rewrite.py
        # contract (the author's contract.json), leaf_test_design.py design_tests (the designer's knowledge) and
        # _stated (a reviewer's statements), strategies/controller.py _workspace (contract.json and knowledge
        # records), job_tools/history.py get_knowledge
        "EFFECT_ENTRY": "author,controller,test_designer,test_reviewer,host contract sentence",
        "UNFOLLOWED_STANDS": "author,controller,test_designer,test_reviewer,host contract sentence",
        "UNNAMED_ENTRY": "author,controller,test_designer,test_reviewer,host contract sentence",
        "evidence": "author,controller,test_designer,test_reviewer,host contract sentence",
    },
    "es_imports.py": {
        "_BUILTINS": "code",  # the names of Node's own modules
    },
    "es_knockout.py": {
        "_CALL": "code",  # JavaScript the knockout adds to a file
        "_LOAD": "code",  # JavaScript the knockout adds to a file
        "_STATEMENT": "code",  # words of the language that a statement begins with
        "_WORDS": "code",  # reserved words of the language
        "index_places": "code",  # a query of the code index
    },
    "es_modules.py": {
        # leaf_test_design.py design_tests writes design_static_es.reader() at READER beside the program of a
        # designer of vitest files
        "<source>": "test_designer program",
        "_BEFORE_VALUE": "code",  # words of the language the reader tells tokens by
        "_NOT_CALLED": "code",  # words of the language the reader tells tokens by
        "_NO_TYPE_WORDS": "code",  # words of the language the reader tells tokens by
        "_OPERATOR_WORDS": "code",  # words of the language the reader tells tokens by
    },
    "es_slowdown.py": {
        # JavaScript the slowdown adds at the end of a module it slows or marks (_written), in an arm of a trial
        "_END": "code",
    },
    "evidence_store.py": {
        # the summary's unknown and a test record's coverage; evidence_store.py discover_evidence and
        # inspect_evidence return them (mcp_server.py)
        "_content": "host note",
        # next_step of the summary that evidence_store.py discover_evidence returns; mcp_server.py discover_evidence
        # hands it to the host
        "_content:next_step": "host next step",
    },
    "execution.py": {
        # execution.py _node_lost_in_freeze ends with it what the record of a job says that failed in its freeze
        # (_worker): how such a job is started again; a host reads it with execution_job_status
        "AGAIN_FROM_A_REVIEW": "host next step",
        # what a paused or stopped job's record says of why and how to go on (execution.py _worker, _status); a host
        # reads it with execution_job_status
        "BaselineUnusable": "host next step",
        "CandidateChangedByChecks": "host next step",
        "CheckpointInvalid": "host next step",
        "ControllerUnanswered.__init__": "host next step",
        "EXCLUDED_REPORTED": "host next step",
        "ExecutionController._status": "host next step",
        "FREEZE_INTERRUPTED": "host next step",
        "RunnerArgvRefused": "host next step",
        "RuntimeIncompatible": "host next step",
        "ScopeFailures.__init__": "host next step",
        "UNATTENDED_HINT": "host next step",
        "_budget_pause": "host next step",
        "_gpus_asked": "host next step",
        "_node_cause": "host next step",
        # what such a record says a next job is given after a batch was ended for its memory (execution.py
        # _node_cause, _lost_in_freeze); a host reads it with execution_job_status
        "_memory_advice": "host next step",
        # what such a record says where the request that was sent once more with half the checks at once ended
        # another way: that memory had ended the batch before, and what a job that sends it again does
        # (execution.py _node_cause, _lost_in_freeze)
        "_after_memory": "host next step",
        "_node_unusable": "host next step",
        "_trial_pause": "host next step",
        "_unrunnable_gate": "host next step",
        # what _other_cut adds to scopes.unknown_rule for a job whose plan states a rule this version does not cut
        # by, one ending for each of its two callers. The message of the RuntimeMismatch that refuses the resume
        # that would take the job onto this code (_resume: the error of resume_execution_job) says that nothing of
        # the job was changed and which version resumes it; that of the RuntimeIncompatible that a worker raises
        # (_require_known_cut) says that nothing was run and that no resume continues the job
        "_other_cut": "host next step",
        # an event of a main job's record (code draft_not_resumed), which _resume writes where the resume of a main
        # job leaves its draft job stopped: why, and what resumes it; a host follows a job by its events
        # (execution_job_status)
        "ExecutionController._resume_draft": "host next step",
        # the event, and for a job that was paused the error, that _refuse_resume writes into the job's record itself
        # when _resume finds that a resume can never succeed: why it was refused; a host reads it with
        # execution_job_status
        "_refuse_resume": "host next step",
        # what a paused or stopped job's record says of why and how to go on, as _worker settles it, and two events of
        # a main job's record on its draft job (codes draft_held, draft_not_reached); a host reads them with
        # execution_job_status. The row also decides the message of the watchdog's ResourceTrackingFailed, for which
        # no reader was traced
        "_worker": "host next step",
        # the exception's own message, kept in the job's private failure.json
        "ControllerUnanswered.__init__|[The controller's agent did not answer": "error",
        "ExecutionController._draft": "status",  # the message of the first event of a draft job's record
        # only ever a part of the message of the RuntimeError that refuses the owner's adopting resume of a job its
        # worker still runs (nanolize job-resume --adopt-runtime; the MCP tool does not take the word)
        "ExecutionController._resume|its worker runs it on nanolize": "error",
        # an event of the job's record that tells what to do; a host follows a job by its events
        # (execution_job_status), as the skill tells it to
        "ExecutionController.hold|The owner asked the job to hold. It has no checkpoint yet": "host next step",
        "_freeze_designed_tests|No scenario files are designed": "host next step",
        "_worker|The draft job of this pair ({partner}) did not take the cancel": "host next step",
        "_worker|The draft job of this pair ({partner}) paused by itself": "host next step",
        "ExecutionController.submit": "status",  # messages of the first events of a new job's record
        # what the record of a job says that its owner held between two steps, and how its owner goes on: the message
        # of the pause or the error of the stop (execution.py _worker; job_debug.py _held, as HELD); a host reads it
        # with execution_job_status
        "HELD_SAID": "host next step",
        # execution.py _require_readable ends with it the text of SelectionUnreadable where a Python file did not
        # parse, which execution_server.py returns as a refused Submit's detail
        "PARSED_BY": "host refusal",
        # the class's public_reason, which nobody is given: the worker answers this class with a literal of its own
        # (_worker), and _refuse_resume never gets one
        "ProgressChanged": "status",
        # execution.py _node_lost_in_freeze says it, in the record of a job that failed in its freeze (_worker), where
        # the batch ran out of the time it had asked for: what the next job is given; a host reads it with
        # execution_job_status
        "RAN_OUT_IN_FREEZE": "host next step",
        # joined into the sentences of _unconfigured_leaf_steps and _unconfigured_performance (submission_refusals)
        "TEMPLATE_FORM": "host refusal",
        # a label in place of a check's number in events, the stop's message and the pair's records
        "UNNUMBERED": "status",
        # only ever the end of the message of the RuntimeError that refuses the owner's adopting resume of a pair's
        # main job while its draft job is under way (_resume, _resume_draft)
        "_DRAFT_UNDER_WAY": "error",
        # only appended to the ValueError of _candidate_tree and of leaf_test_design._copied
        "_GITLINK_HELD": "error",
        # what _no_test_template puts around its sentence in a selection that holds leaves with a command of their
        # own language: read where that sentence is (the audit's note of execution_readiness.py _undesigned, and
        # the start of an event of the design)
        "_NO_TEMPLATE_BESIDE": "host note",
        "_STOP_TEXT": "status",  # the message of the repair_stopped event and the summary of the job's result
        # an event of the job's record that tells what to do (runtime_adopted_not_started, after an adopting resume
        # whose worker could not be started: where the job is resumed from); a host follows a job by its events
        # (execution_job_status), as the skill tells it to
        "_adoption_not_started": "host next step",
        # only ever the message of the RuntimeMismatch that refuses the owner's adopting resume of a job of another
        # operation contract (_resume)
        "_adoption_refused": "error",
        "_adoption_said": "status",  # the message of the runtime_adopted event of a job's record (_resume)
        # _unconfigured_leaf_steps ends with it its refusal for a missing designers' runner, where the selection holds
        # leaves of a compiled language that a designer is started for (submission_refusals)
        "_compiled_asked_said": "host refusal",
        "_deliver_report_site": "status",  # the message of report_site in the job's result (job_tools/deliver.py)
        # the reasons recorded in designed-tests.json for the designed files that broke a retained check and were
        # taken out again (round baseline), and the message of the event that says so; no designer reads them
        "_drop_breaking": "status",
        # the reason recorded for the dropped files in designed-tests.json (round baseline)
        "_drop_designs": "status",
        # the reasons recorded in designed-tests.json for the designed files whose own checks did not pass in the
        # capture after their design and that were taken out again (round baseline), and the message of the event
        # that says so; no designer reads them (no round follows a capture)
        "_drop_failing": "status",
        # the job's private attempts/N/feedback.json (job_tools/decide.py), which no agent is given; an author's
        # feedback.json is rewrite.safe_feedback's
        "_feedback": "status",
        "_freeze_designed_tests": "status",  # part of the message of the design's event
        "_frozen_commands": "status",  # part of the message of the performance_commands_frozen event
        "_lost_designs": "status",  # part of the message of the design's event (_freeze_designed_tests)
        # what a paused or stopped job's record says of why and how to go on (execution.py _node_lost_in_freeze,
        # _worker); a host reads it with execution_job_status
        "_lost_in_freeze": "host next step",
        "_migration_ended": "status",  # part of the message of the design's event (_freeze_designed_tests)
        # the sentence _no_test_template gives of a job without a command for one designed test file:
        # execution_readiness.py _undesigned joins it into the audit's note (check_notes of start_execution_review's
        # receipt), and _freeze_designed_tests begins an event of the design with it
        "_no_test_template_for": "host note",
        "_other_runtime": "error",  # only ever the message of RuntimeMismatch (a resume, job_debug's calls by hand)
        "_performance_designed": "status",  # part of the message of the design's event (_freeze_designed_tests)
        # _unconfigured_leaf_steps ends with it its refusal for a missing pytest command, where the selection holds
        # leaves of a compiled language: which capabilities the command is for (submission_refusals)
        "_pytest_asked_said": "host refusal",
        # job_tools/freeze.py baseline_problems catches it: problems of capture_baseline's result, acceptance's
        # baseline_problems
        "_require_behavior_baseline|Behavior baseline did not pass its": "controller,host note",
        "_require_behavior_baseline|No behavior contract remains: the checks": "controller,host note",
        "_require_behavior_baseline|No stable output comparison remains:": "controller,host note",
        "_require_behavior_baseline|Strict execution has no frozen usable": "controller,host note",
        # SelectionUnreadable.public: what the review page shows whoever pressed Submit (execution_server); a host
        # gets the detail
        "_require_readable": "people",
        # leaf_test_design.py design_tests: scope()'s reasons of a refused file go into its designer's payload as
        # feedback (RETURNED)
        "_scope_trial": "test_designer refusal",
        # the reason recorded in the job's record of the original checks (original_checks.settle)
        "_settle_migration": "status",
        # submission_refusals: submit_refusals of start_execution_review's receipt (execution_server.py) and the
        # refusal of a Submit
        "_unconfigured_leaf_steps": "host refusal",
        "_unconfigured_performance": "host refusal",
        "_unverifiable": "host refusal",
        "_unresolved_failures": "status",  # the problem of an item of the owner's private unresolved-failures.json
        "_unreviewed_designs": "status",  # part of the message of the design's event (_freeze_designed_tests)
        "_unrevised_designs": "status",  # part of the message of the design's event (_freeze_designed_tests)
        # a line on the worker's standard error, which is the job's log
        "_worker|nanolize worker: the job record is": "error",
        "batch_events": "status",  # messages of job events on a batch of checks (check_executor.told)
        # review_chat.py reply: ExecutionController.budget_note is one of planning_notes in the chat's payload; the
        # review page too
        "budget_note": "review_chat note",
        "checks_place": "status",  # the message of a job event (job_runner._run)
        "installing_message": "status",  # the message of a job event (_installation_phase)
        "local_pair_said": "status",  # the message of the first event of each job of a local pair (submit, _draft)
        # execution_server.py start_execution_review: submit_warnings of the receipt of a review that has no
        # installation check: what a job of it can end as at best, and what to add before Submit
        "no_installation_said": "host next step",
        # execution.py status: the note of other_code in the status of a job that runs on other nanolize code than
        # the session that reads it (execution_job_status): what the session does with the job. Also the message of
        # the RuntimeMismatch that refuses its resume and a call by hand of its tools, for a job its owner took onto
        # that code (_other_runtime: _resume, job_debug.py authorize and _manual; execution_server.py
        # resume_execution_job)
        "other_code": "host next step",
        "public_reason": "code",  # a phrase looked for in the check executor's reason, behind which the path is cut
    },
    "execution_backends.py": {
        # execution_server.py _perform: the error of a refused Submit that a browser reads; the owner's channel is
        # given the detail
        "FileLocksUnsupported": "people",
        "LocalBackend._observed": "status",  # the message of where a job's worker runs, in the job's status
        # doctor.py task_doctor returns the probe as the detail of its executor item (mcp_server task_doctor)
        "SlurmBackend.probe": "host note",
    },
    "execution_readiness.py": {
        # job_tools/acceptance.py coverage_observation returns them as limitations of the audit_coverage job tool's
        # result
        "LIMITATIONS": "controller,host note",
        # what a host writes to give a job the build shell of a compiled language: joined into the note of _unshelled
        # (below), into the remedy of a trial's answer on the designed tests (leaf_test_design.py _compiled_answer,
        # which the capture_capability_baseline tool returns) and into an event of a job's design
        # (execution.py _freeze_designed_tests)
        "_BUILD_SHELLS": "host note",
        # execution_server.py start_execution_review returns the notes' detail as check_notes of the receipt
        # (mcp_server tool)
        "_notes": "host note",
        "_undesigned": "host note",
        "_unreached": "host note",
        "_unshelled": "host note",
        # the detail of an issue kept in the job's execution-readiness.json; agents are given the issue's code
        # without it
        "audit_execution_readiness": "status",
        # ReadinessBlocked.details: execution_server.py _perform answers them as detail, which
        # submit_execution_review raises to its caller
        "audit_execution_readiness|A check freezes the files and directori": "host refusal",
        "audit_execution_readiness|Check {name} would freeze production": "host refusal",
        "audit_execution_readiness|The check compares exit codes, and such": "host refusal",
        "audit_execution_readiness|{said}A file that is a test is named": "host refusal",
        "audit_execution_readiness|{…}. The commit that a job rewrites": "host refusal",
    },
    "execution_server.py": {
        # errors of the review page's requests, shown in a browser; the owner's channel passes on the detail beside
        # them
        "ReviewHandler": "people",
        # errors of the control channel's answer that submit_execution_review replaces, or drops for the detail
        # beside them
        "ReviewHandler._owner_submit": "status",
        # execution_server.py _owner_submit answers it and submit_execution_review raises it to the tool's caller
        # (mcp_server)
        "ReviewHandler._owner_submit|This public review is still starting": "host refusal",
        "ReviewServer.owner_refusal": "host refusal",
        # execution_server.py _perform: the detail of a Submit the scope check refuses, on the owner's channel alone:
        # the findings and which locked selection keeps what the kept files use; submit_execution_review raises it
        # to its caller
        "ReviewHandler._perform:detail": "host next step",
        "ReviewHandler._send": "code",  # a header of an HTTP answer
        # execution_server.py _owner_submit relays it from a public review's gateway; submit_execution_review raises
        # it to its caller
        "ReviewHandler.do_GET|Executor status is temporarily": "host refusal",
        # the error of the control channel's answer; its callers do not pass it on
        "ReviewHandler.do_GET|Local owner control authorization": "status",
        "ReviewHandler.do_POST|Local owner control authorization": "status",
        "_SELECTION_NOTES": "people",  # a planning note of the review page
        # the error of a job action that the review page or the run page asked for, shown in a browser
        "_control_refusal": "people",
        "_guarded_note": "people",  # part of a planning note of the review page
        # execution_server.py _known_refusals: the sentence of the readiness audit's refusal in submit_refusals of
        # start_execution_review's receipt, with where the receipt holds the audit
        "_known_refusals": "host refusal",
        # an exception that execution_server.py _owner_submit catches and answers as detail; submit_execution_review
        # raises it to its caller
        "_owner_selection|retain_percent must be a number above 0": "host refusal",
        # execution_server.py _readiness_refusal: advice of a refused selection; _perform answers a Submit with it,
        # which submit_execution_review raises to its caller (a page shows it too), and _known_refusals puts it into
        # submit_refusals of start_execution_review's receipt
        "_readiness_refusal|Deselect the listed capabilities": "host next step",
        "_readiness_refusal|The owner has to correct the checks": "host next step",
        "_review_plan": "people",  # planning notes of the review page
        # execution_server.py start_execution_review: submit_warnings of the receipt, where the latest trial of the
        # commit found what ends a job in its first capture: which checks, and what to correct before Submit
        "_trial_warnings": "host next step",
        # execution_server.py _worker writes it as the receipt's error, which _safe_receipt returns from
        # execution_review_status
        "_worker": "host next step",
    },
    "extension_knockout.py": {
        "_PARTS": "code",  # what both programs below read of a loaded module
        "_PROBE": "code",  # the program the probe of a matrix runs with a check's interpreter
        "_HOOK": "code",  # the startup file a knocked run of a check loads before its own
    },
    "failure_digest.py": {
        "_SHAPES": "code",  # patterns of the interpreter's TypeError messages, compiled
    },
    "git_view.py": {
        "_make": "code",  # an argument of a git command
    },
    "graph_contract.py": {
        # graph_contract.py static_limitation: first of convert's limitations, which mcp_server.propose_contract
        # returns
        "BOTH_READ": "host note",
        "ES_STATIC": "host note",
        "PYTHON_STATIC": "host note",
        "static_limitation": "host note",
        # an interface entry of the manifest a conversion writes, which the host is told to review: rewrite.py
        # contract (the author's contract.json), leaf_test_design.py design_tests (the designer's knowledge) and
        # _stated (a reviewer's statements), strategies/controller.py _workspace (contract.json and knowledge
        # records), job_tools/history.py get_knowledge
        "CUT_STANDS": "author,controller,test_designer,test_reviewer,host contract sentence",
        "STATED_ATTRIBUTE": "author,controller,test_designer,test_reviewer,host contract sentence",
        "STATED_NAME": "author,controller,test_designer,test_reviewer,host contract sentence",
        "STRUCTURE_STANDS": "author,controller,test_designer,test_reviewer,host contract sentence",
        # graph_contract.py notice: the notice of the answers of mcp_server.plan_capabilities and
        # execution_server.start_execution_review
        "ENTRY_POINTS_NOTICE": "host note",
        "NO_CONTRACT_NOTICE": "host note",
        "PROPOSED_NOTICE": "host note",
        "WORDS_ONLY_COMPILED_NOTICE": "host note",
        "WORDS_ONLY_COMPILED_NO_PYTEST_NOTICE": "host note",
        "WORDS_ONLY_NOTICE": "host note",
        "notice": "host note",
        # graph_contract.py convert: the report's limitations, which mcp_server.propose_contract returns to the host
        "ES_CHECKS": "host note",
        "convert": "host note",
        "INHERENT": "code",  # the names every module object has, matched against dotted names
        # leaf_coverage.py: the reason in the detail of a coverage finding for an exempted internal leaf
        "INTERNAL_REASON": "status",
        # graph_contract.py convert: not_converted of the report mcp_server.propose_contract returns
        "NOT_CONVERTED": "host note",
        # graph_contract.py convert: recovery_skipped of the report mcp_server.propose_contract returns (why, and
        # what to do)
        "NO_BRANCH": "host note",
        "NO_REPOSITORY": "host note",
        "OWNER_BRANCH": "host note",
        # graph_contract.py convert: proposed_without_evidence.note of the report mcp_server.propose_contract returns
        "PROPOSED_NOTE": "host note",
        # graph_contract.py convert: carry_notes of the report, which mcp_server.propose_contract tells the host to
        # pass on
        "_beside_kept": "host note",
        "_kept": "host note",
        # graph_contract.py _candidates: hint of a carry_candidates entry of the report mcp_server.propose_contract
        # returns
        "_candidates": "host note",
        # graph_contract.py _commit_of: recovered_files.command of convert's report; mcp_server.propose_contract
        # tells the host to run it
        "_commit_command": "host next step",
        # why a file was kept: the note of a carried capability the conversion writes into the manifest
        "_kept:note": "status",
        "require_recovered_files": "error",  # the start of a ValueError's message
    },
    "input_branch.py": {
        # names a job or a review that still uses the worktree, for in_use and for the messages of errors
        "_needing": "status",
        # input_branch.py _preflight: next_step of the result open_input returns (mcp_server open_input_branch)
        "_preflight": "host next step",
    },
    "job_debug.py": {
        "_settled": "status",  # an event's message
        "authorize": "status",  # an event's message
        # the message of a step that did not run, in the list that job_operation returns: what happened
        "step": "status",
    },
    "job_tools/__init__.py": {
        # __init__.py _blocked: the reason _call returns for a call on a delivered job, and catalog's blocked
        # (job_debug.py describe)
        "DELIVERED": "controller,host refusal",
        # __init__.py summary_for: check_installation's summary in catalog (job_debug.py describe); no controller is
        # sent a tool's summary
        "INSTALLATION_WITHOUT_PYTHON": "host job-tool summary",
        # __init__.py _unfinished: the result's reason of an interrupted operation, which history.py view shows a
        # controller and a host
        "INTERRUPTED": "controller,host note",
        # joined into outcome_event's sentence of a comparison that ran no check of a candidate whose preparation
        # did not pass: why, in the words of a public event
        "NOT_BUILT": "status",
        "outcome_event": "status",  # the sentence of a public event on how a tool's call ended (_announce)
        # controller.py _runnable catches the conflict and journals its words as the reason of the call's invalid
        # receipt; a host reads it in the decision's record (job_debug.py describe, the job_state tool) or in the
        # journal (job_tools/history.py view)
        "recorded|Request id {request_id} already names": "controller,host refusal",
        "recorded|The operation of request id ": "controller,host refusal",
    },
    "job_tools/acceptance.py": {
        # acceptance.py evaluate_acceptance: the report's limitations, in evaluate's result and the delivered result;
        # no round's context holds them
        "LIMITATIONS": "host note",
        # deliver.py _deliverable (deliver's blocked reason, the tools table) and acceptance.py delivery, whose
        # reason summary gives every round
        "UNDELIVERABLE": "controller,host refusal",
        # requires of audit_coverage, measure_code, evaluate_acceptance (catalog's blocked); controller.py
        # HIDDEN_TOOLS hides all three
        "_prepared": "host refusal",
        # acceptance.py delivery: the reason of a blocked delivery, returned by deliver and given to every round by
        # summary
        "delivery": "controller,host refusal",
        # evaluate_acceptance's adopt in catalog's params (job_debug.py describe); controller.py HIDDEN_TOOLS and
        # HIDDEN leave it out
        "evaluate": "host parameter description",
        # acceptance.py measure: limitations of measure_code's result; controller.py HIDDEN_TOOLS keeps the tool from
        # the controller
        "measure_code": "host note",
    },
    "job_tools/authoring.py": {
        "BUILD_EVENT": "status",  # the event of an author call that is told where a preparation failed
        # a candidate id of the candidate tools: controller.py _definition (the tools table) and catalog
        # (job_debug.py describe)
        "CANDIDATE_ID:description": "controller,host parameter description",
        # run_agent's charge in catalog's params (job_debug.py describe); controller.py HIDDEN leaves it out of the
        # controller's table
        "CHARGE:description": "host parameter description",
        # discard_drafts of the restoring tools: controller.py _definition (the tools table) and catalog
        # (job_debug.py describe)
        "DISCARD:description": "controller,host parameter description",
        "EVENTS": "status",  # the event of an author call (run_agent, _pipeline_call)
        # merge_candidate_parts' on_conflict: controller.py _definition (the tools table) and catalog (job_debug.py
        # describe)
        "ON_CONFLICT:description": "controller,host parameter description",
        # merge_candidate_parts' parts: controller.py _definition (the tools table) and catalog (job_debug.py
        # describe)
        "PARTS:description": "controller,host parameter description",
        # an author request's issue_ids: controller.py _definition (the tools table) and catalog (job_debug.py
        # describe)
        "REQUEST:description": "controller,host parameter description",
        "RESTORED": "status",  # the event of a restore the fixed pipeline scheduled (restore_candidate)
        # an author call's scope: controller.py _definition (the tools table) and catalog (job_debug.py describe)
        "SCOPE:description": "controller,host parameter description",
        "SPEEDING_EVENT": "status",  # the event of a performance repair's author call
        "UNBUILT_EVENT": "status",  # the event of a repair's author call for a candidate that was not built
        # authoring.py spend raises it as Refused: the reason of an author call's blocked result (__init__.py _call)
        "_over": "controller,host refusal",
        # authoring.py refuse keeps it in rejection.json; decide.py _after_rejection puts it into the author's
        # feedback.rejected_output
        "_pipeline_call": "author feedback",
        # requires of the candidate tools: blocked in controller.py _tools and in catalog, and the reason __init__.py
        # _call returns
        "_sealed": "controller,host refusal",
        # requires of the author tools: blocked in controller.py _tools and in catalog, and the reason __init__.py
        # _call returns
        "authorable": "controller,host refusal",
        # authoring.py refuse keeps it in rejection.json; request_feedback gives it to the next author call as
        # feedback.rejected_output
        "run_agent:message": "author feedback",
    },
    "job_tools/contract.py": {
        # contract.py save_contract: limits of the contract record, an artifact job_debug.py artifact returns to a
        # host (job_state)
        "LIMITS": "host note",
        # contract.py validate_revision raises it as Refused: the reason of request_revision's blocked result
        "NO_CHANGE": "controller,host refusal",
        "UNPLANNED": "controller,host refusal",
        # contract.py _additions raises it as Refused: the reason of request_revision's blocked result
        "TAKEN": "controller,host refusal",
        # requires of save_contract and request_revision: blocked in controller.py _tools and in catalog, and the
        # reason __init__.py _call returns
        "_frozen": "controller,host refusal",
        # save_contract's result under evidence, a key history.py view leaves out: only a caller by hand
        # (job_debug.py call) reads it
        "_save_contract_tool": "host note",
        # contract.py grant: the result of an owner's authorization, which job_debug.py authorize returns
        # (job_operation)
        "grant": "host next step",
    },
    "job_tools/decide.py": {
        # an event of the job's record that tells what to do; a host follows a job by its events
        # (execution_job_status), as the skill tells it to
        "_after_rejection|the job pauses; resume it once the runner": "host next step",
        "_after_rejection|{summary}[a saved candidate is restored": "host next step",
    },
    "job_tools/deliver.py": {
        # deliver.py deliver_current joins it into the reason of a delivery its require held back (outcome blocked)
        "REQUIRE": "controller,host refusal",
        "_RECEIVES_WITHOUT_MAINTENANCE": "code",  # an option of git push
        "_adopted": "status",  # words of the summary of a fixed job's delivery: its terminal event and result
        # deliver.py deliver_current raises it as Refused for adopt, a fixed job's option controller.py HIDDEN keeps
        # from the controller
        "_adopted_deliverable": "host refusal",
        # an event of the job's record that tells what to do; a host follows a job by its events
        # (execution_job_status), as the skill tells it to
        "_carry_candidates|Code of this edition that could have been kept": "host next step",
        # requires of deliver: blocked in controller.py _tools and in catalog, and the reason __init__.py _call
        # returns
        "_deliverable": "controller,host refusal",
        "_gap_words": "status",  # words of a delivery's summary sentence
        # deliver.py _lacks: the note of lacks.submodules in the delivered job's result, which a host reads with the
        # job's record
        "_lacks": "host note",
        "_left_out_clause": "status",  # words of a delivery's summary sentence
        "_left_out_words": "status",  # words of a delivery's summary sentence
        "_summary": "status",  # the delivery's public sentence: its terminal event and result
        "deliver_current": "code",  # the tool's effects
        # deliver's require: controller.py _definition (the tools table) and catalog (job_debug.py describe)
        "deliver_current:description": "controller,host parameter description",
        # deliver.py deliver_current returns it as the reason of a delivery its require held back (outcome blocked)
        "deliver_current:reason": "controller,host refusal",
        # deliver's adopt in catalog's params (job_debug.py describe); controller.py HIDDEN leaves it out of the
        # controller's table
        "deliver_current|Fixed jobs only: deliver as the adopted": "host parameter description",
    },
    "job_tools/freeze.py": {
        # freeze.py untested_capabilities returns it as advice; deliver.py _untested puts it into the delivered
        # result. Also an event
        "ADVICE": "host next step",
        "STOPPED_ADVICE": "host next step",
        # a sentence of the event unverified_on_original (_say_unverified_on_original)
        "NODE_SKIPPED_WARNING": "status",
        # joined into the event of a candidate's preparation that failed a second time (prepare_target)
        "NO_AUTHOR": "status",
        "_say_settled": "status",  # the events of what the job kept and left out for want of verification
        # an event of the job's record that tells what to do; a host follows a job by its events
        # (execution_job_status), as the skill tells it to
        "_say_settled|This edition does not hold {capabilities}, which cannot be verified": "host next step",
        "_say_untested": "status",  # the seal's event on selected capabilities without a valid test
        "_say_unverified_on_original": "status",  # the event unverified_on_original
        "_scope_baseline": "status",  # the event of a scope baseline that could not be made or prepared
        # the event of a scope baseline's run, and a detail joined into the event of one that was not prepared
        "_scope_run_in": "status",
        "_seal_caps": "controller,host note",  # freeze.py _seal_caps: caps_reason of seal_contract's result
        # requires of settle_untested: blocked in controller.py _tools and in catalog, and the reason __init__.py
        # _call returns
        "_settles": "controller,host refusal",
        # freeze.py seal_contract joins it into its Refused: why the baseline is not one a comparison would use
        "_unsealable": "controller,host refusal",
        # words of the capture's and the seal's events on a baseline that is no usable oracle
        "_unusable_said": "status",
        # freeze.py seal_contract and usability return it under problems; acceptance.py summary gives it to every
        # round as baseline_problems
        "baseline_problems": "controller,host note",
        "design_original_tests": "code",  # the tool's effects
        # design_leaf_tests' leaves: controller.py _definition (the tools table) and catalog (job_debug.py describe)
        "design_original_tests:description": "controller,host parameter description",
        "prepare_target": "status",  # joined into the events of a candidate's preparation that failed a second time
        "prepare_target|execute_checks write_state": "code",  # the tool's effects
        # freeze.py seal_contract joins it into its Refused (through stale and capture_owed): why the baseline is not
        # current
        "redesigned": "controller,host refusal",
        # freeze.py seal_contract joins it into its Refused (_unsealable); acceptance.py gives it as a gap's stale in
        # every round's context
        "stale": "controller,host refusal",
    },
    "job_tools/history.py": {
        "cancel_operation": "controller,host note",  # history.py cancel_operation: the hint of its not_found result
        "get_knowledge": "controller,host note",  # history.py get_knowledge: the limitations of its result
        # the hint of get_operation_status' not_found result; controller.py HIDDEN_TOOLS keeps the tool from the
        # controller
        "get_operation_status": "host note",
        # controller.py _workspace writes knowledge_index's answer into every round's workspace as
        # knowledge/index.json
        "knowledge_index": "controller note",
    },
    "job_tools/joins.py": {
        "_mixed_words": "status",  # the event carried_joins_checked
        "delivered": "status",  # the event carried_joins_checked
        "gap_words": "status",  # the gap's words in the summary of a fixed job's delivery (deliver.py _adopted)
    },
    "job_tools/manage.py": {
        # manage.py request_clarification and contract.py _request_revision_tool return it as the result's note
        "UNATTENDED": "controller,host note",
        # flag_check's check: controller.py _definition (the tools table) and catalog (job_debug.py describe)
        "flag_check": "controller,host parameter description",
        # record_unknown's status: controller.py _definition (the tools table) and catalog (job_debug.py describe)
        "record_unknown:description": "controller,host parameter description",
        # manage.py record_unknown returns it as the reason of a blocked result
        "record_unknown:reason": "controller,host refusal",
        # manage.py request_clarification returns it as the reason of a blocked result
        "request_clarification": "controller,host refusal",
    },
    "job_tools/pair.py": {
        # requires of finish_draft: catalog's blocked, and controller.py _tools in a draft job in parallel mode
        # (hidden_tools)
        "_finishable": "controller,host refusal",
        # requires of import_draft (catalog's blocked, a call by hand); controller.py HIDDEN_TOOLS keeps the tool
        # from the controller
        "_importable": "host refusal",
        # an event of the job's record that tells what to do; a host follows a job by its events
        # (execution_job_status), as the skill tells it to
        "_unavailable|The draft job of this pair ({partner}) did not take the cancel": "host next step",
        "import_draft": "status",  # the reason the job records with the candidate its import saves
        # __init__.py _call returns it as the blocked reason: calls by hand, and two tools controller.py hidden_tools
        # keeps from a draft job's agent
        "refusal": "host refusal",
        "session_commands": "status",  # what the delivered result's pair.session_commands reports as not read
    },
    "job_tools/suggest.py": {
        "_said": "status",  # the paths the event carry_suggested names
        # an event of the job's record that tells what to do; a host follows a job by its events
        # (execution_job_status), as the skill tells it to
        "delivered|{count} performance [criterion is | criteria are] still failed": "host next step",
    },
    "job_tools/verify.py": {
        # verify.py observe_checks (with timing) and run_benchmark return it as the result's limitations
        "TIMING_LIMITS": "controller,host note",
        # requires of compare_behavior: blocked in controller.py _tools and in catalog, and the reason __init__.py
        # _call returns
        "_comparable": "controller,host refusal",
        # what verify.py _workspace returns for the observing tools: blocked in controller.py _tools and in catalog,
        # and the reason __init__.py _call returns
        "_unprepared": "controller,host refusal",
        # requires of the tools that observe the candidate: blocked in controller.py _tools and in catalog, and the
        # reason __init__.py _call returns
        "_workspace": "controller,host refusal",
        "observe_behavior": "code",  # the name of a record's file
        "observe_checks": "status",  # the event of a run of checks (_run)
        # run_checks' timing: controller.py _definition (the tools table) and catalog (job_debug.py describe)
        "observe_checks:description": "controller,host parameter description",
        "observe_installation": "code",  # the tool's effects
    },
    "job_tools/workspaces.py": {
        # workspaces.py _author: the problem of a rejected call in run_workspace_agents' result and in the context's
        # workspaces
        "_author": "controller,host refusal",
        # requires of the workspace tools: blocked in controller.py _tools and in catalog, and the reason __init__.py
        # _call returns
        "_frozen": "controller,host refusal",
        # requires of run_parallel_agents: blocked in controller.py _tools and in catalog, and the reason __init__.py
        # _call returns
        "_parallel": "controller,host refusal",
        # workspaces.py _split: the reason of the blocked merge in run_parallel_agents' result
        "_split": "controller,host refusal",
        "_unsaved": "controller,host note",  # workspaces.py run_parallel_agents returns it as a request's not_saved
        # workspaces.py _known joins it into its Refused for an author batch; _status returns it as a workspace's
        # problem
        "_usable": "controller,host refusal",
        "run_parallel_agents": "status",  # the event of a parallel group (_batch)
        # run_parallel_agents' group, base and discard_drafts: controller.py _definition (the tools table) and
        # catalog (job_debug.py describe)
        "run_parallel_agents:description": "controller,host parameter description",
    },
    "keep_rule.json": {
        "<file>": "code",  # the table's own description: no code reads the key about
        # why a library is in the table, for whoever maintains it: keep_rule.py reads the names alone
        "kernel_compilers": "code",
        "kernel_constructors": "code",
        # keep_rule.py survey: hint of a project_files candidate (carry_candidates of graph_contract.py convert's
        # report; kept_candidates of the payload that review_chat.py _candidates gives the review's chat and advice)
        "project_files": "review_chat,host note",
    },
    "keep_rule.py": {
        # keep_rule.py survey: a candidate's hint; graph_contract.py convert returns it under carry_candidates, and
        # review_chat.py _candidates puts it into the payload of the review's chat and advice (kept_candidates)
        "survey": "review_chat,host note",
        # the reason written beside a library the host confirmed, in the table of compilers the survey reads names
        # from: listed where it was
        "survey:why": "host note",
        # keep_rule.py survey: the notes, which graph_contract.py convert returns as carry_notes: no review is given
        # them
        "survey| (no recipe declares any input)": "host note",
        "survey|%d %s of device source": "host note",
        "survey|The declared input": "host note",
        # the evidence of a kept file alone: graph_contract.py _kept makes it the note of a carried capability in the
        # manifest
        "survey|a build file of the kept extension": "status",
        "survey|the small __init__.py of a directory": "status",
    },
    "kept_names.py": {
        # execution_server.py catches KeptNamesDropped at Submit and answers with its text (sentence), which
        # submit_execution_review hands to the host and a page shows its owner
        "sentence": "host refusal",
        "started_anyway": "status",  # the message of a job's queued event (execution.py submit)
    },
    "knowledge.py": {
        # quoted in knowledge.py _package's refusal of an earlier version's package, which job_tools/history.py
        # get_knowledge returns as Refused
        "EARLIER_LIMITATION": "controller,host refusal",
        # knowledge.py write_knowledge_package for an author; job_tools/history.py knowledge_index for a controller;
        # query_knowledge's result for a host
        "LIMITATIONS": "author,controller,host note",
        "_START": "code",  # a part of the regular expressions that find a local path in text
        "_WINDOWS": "code",  # regular expressions that find a local path in text
        # knowledge.py normalize_knowledge raises it for a package with test facts; job_tools/history.py
        # get_knowledge returns it as Refused
        "_earlier": "controller,host refusal",
        # job_tools/history.py get_knowledge catches the ValueError and returns its text to the caller as Refused
        "_package|This knowledge package was written by": "controller,host refusal",
        "query_knowledge|Unknown selected capability": "controller,host refusal",
        # mcp_server.py query_agent_knowledge hands a host the words as the error of its call (_invoke). The job tool
        # get_knowledge never raises it: its own schema refuses such a limit or query first (job_tools.invoke)
        "query_knowledge|Knowledge query limit must be": "host refusal",
        "query_knowledge|Knowledge query must be bounded text": "host refusal",
        # leaf_test_design.py _sentence_reasons catches it and returns its words as a reason of a refused file (the
        # designer's feedback); every other caller raises it
        "_text|Invalid bounded ": "test_designer refusal",
        "_text|{name} contains an absolute location": "test_designer refusal",
        "_text|{name} contains implementation-like content": "test_designer refusal",
        # knowledge.py write_knowledge_package writes the records for an author; job_tools/history.py get_knowledge
        # returns them to a controller or host
        "build_knowledge": "author,controller,host contract sentence",
        # only raised as a ValueError by its callers (report_site.py _build, verification_bundle.py _this_version)
        "earlier_version": "error",
        # knowledge_operations.py query_agent_knowledge returns it to a host; job_tools/history.py get_knowledge
        # replaces it for a controller
        "query_knowledge": "host note",
    },
    "languages.json": {
        "<file>": "code",  # the table's own description: languages.py does not read the key about
    },
    "leaf_assignment.py": {
        "static_evidence": "status",  # the detail of a mapping issue of the validity record
        "suggestions": "status",  # the detail of an issue of the validity record
    },
    "leaf_coverage.py": {
        "leaf_coverage": "status",  # the code and detail of a finding of the coverage record
        # leaf_coverage.py leaf_coverage: a warning on what the weaker evidence shows; capture_capability_baseline
        # returns leaf_coverage
        "leaf_coverage|Valid by the weaker knockout": "host note",
    },
    "leaf_test_design.py": {
        # the reason recorded in not_migrated for a test the owner's setting settled; no session is given it
        "CLOCK_SETTLED_REASON": "status",
        # the text of the file with one passing case, by language, that the harness writes where a designed file
        # stands and builds and runs before any designer of a compiled language is asked (_probe_run), and that a
        # trial writes into its copy of the original and into a candidate's tree (check_trial.py run, edition_rounds)
        "COMPILED_PROBES": "code",
        # the end of every remedy of a trial's designed_tests.compiled entry (_compiled_answer, edition_answer;
        # check_trial.py run puts the answer into the trial's record, which mcp_server capture_capability_baseline
        # returns): what a job does for these capabilities as the manifest stands
        "COMPILED_TRIAL_LEFT": "host note",
        # leaf_test_design.py _compiled_answer: the remedy of a trial's designed_tests.compiled entry whose file was
        # not built or did not pass, by its reason (the trial's record, which mcp_server capture_capability_baseline
        # returns): what a host can do before it submits
        "COMPILED_TRIAL_REMEDY": "host next step",
        # leaf_test_design.py _compiled_answer: next_step of a trial's designed_tests.compiled entry whose run was
        # not made or did not end (the trial's record): that nothing is to be done before Submit, and where the job
        # says it
        "COMPILED_TRIAL_UNKNOWN": "host next step",
        # leaf_test_design.py design_leaf_tests returns it as the report's limitations; mcp_server.py
        # design_leaf_tests hands the report on
        "LIMITATIONS": "host note",
        # the detail of the record of a leaf that was given no designer (design_tests, runner failures)
        "NO_EXPORT_DETAIL": "status",
        # the text of the probe test file the harness writes and runs before a design of vitest files
        "PROBE": "code",
        # leaf_test_design.py trial_answer: the note of a trial's designed_tests (check_trial.py run puts it into the
        # trial's record, which mcp_server capture_capability_baseline returns): which command the answer is about
        "TRIAL_NOTE": "host note",
        # leaf_test_design.py _runner_answer: the same note where the trial's runs are of the command a job gives the
        # leaves of TypeScript and JavaScript source beside its Python leaves
        "TRIAL_NOTE_OWN": "host note",
        # leaf_test_design.py trial_answer: next_step of a trial's designed_tests where it is not known whether a
        # designed file is collected: that nothing is to be done before Submit, and where the job says it
        "TRIAL_UNKNOWN": "host next step",
        # the text of the probe test file the harness writes and runs before a design of Jest files
        "PROBE_JEST": "code",
        # the end of the detail that unreached_entry and compiled_untooled give a leaf: what becomes of the
        # capability. A host reads it where it reads UNREACHED_SAID; execution_readiness.py _unreached cuts it off
        # its note by its length
        "UNREACHED_LEFT": "host note",
        # leaf_test_design.py unreached_entry: the detail of a leaf of a compiled language whose own source no
        # knockout reaches, by its reason. A host reads it as the remedy of a trial's designed_tests.compiled entry
        # (_compiled_answer; the trial's record, which mcp_server capture_capability_baseline returns), as the detail
        # of the leaf's runner failure (design_tests; design_leaf_tests' runner_failures), at the end of the job's
        # event for such leaves (execution.py _freeze_designed_tests) and in the readiness note
        # knockout_units_missing (execution_readiness.py _unreached)
        "UNREACHED_SAID": "host next step",
        # what a build that gave no program said, as a part of a sentence: the compiler's places, that it named
        # none, or that the build took longer than its limit. A designer reads it in the reasons of its refused file
        # (_unbuilt; execution.py _scope_trial), a host in the detail of a language's runner failure and at the end
        # of the job's event for it (_probe_once, and _edition_answer through _build_shown) and in a trial's
        # designed_tests.compiled entry (edition_rounds' shown, which edition_answer puts into unresolved and remedy)
        "_build_note": "test_designer,host refusal",
        # leaf_test_design.py _compiled_answer: the remedy of a trial's designed_tests.compiled entry for a language
        # the job has no build shell for, before what execution_readiness.py _BUILD_SHELLS says to write (the trial's
        # record, which mcp_server capture_capability_baseline returns)
        "_compiled_answer:remedy": "host next step",
        # the words after the code outside_external_contract, in the reasons of a refused file: the designer's
        # feedback (design_tests)
        "_contract_reasons|not in the external contract: ": "test_designer refusal",
        # leaf_test_design.py _designer_prompt renders it into test_designer.prompt (forbidden_imports); _run starts
        # the test_designer
        "_designer_prompt": "test_designer prompt part",
        # leaf_test_design.py design_tests writes it at COMPILED_SCRIPT into the workspace of a compiled leaf's
        # designer (_run's files), who is told to build and run its drafts with it (draft_command of its payload)
        "_draft_script": "test_designer program",
        # leaf_test_design.py _compiled_probe returns it where the file with one passing case builds against the
        # original and not in a tree that holds what a candidate holds: the detail of the runner failure of each
        # leaf of that language (design_tests; design_leaf_tests' runner_failures, mcp_server.py result) and the end
        # of the job's event for the language (execution.py _freeze_designed_tests), with what the manifest has to
        # carry; no designer is asked
        "_edition_answer": "host next step",
        # the words after the code outside_external_contract, in the reasons of a refused vitest file: the designer's
        # feedback (design_tests)
        "_es_contract_reasons|not in the external contract: ": "test_designer refusal",
        # leaf_test_design.py _trial puts it into a rejection's reasons; design_tests.ask gives them to the next
        # designer as feedback
        "_knockout_notes": "test_designer feedback",
        # leaf_test_design.py _compiled_probe returns it where the file with one passing case of a compiled language
        # was not built or did not pass on the original: the detail of the runner failure of each leaf of that
        # language (design_tests; design_leaf_tests' runner_failures, mcp_server.py result) and the end of the job's
        # event for the language (execution.py _freeze_designed_tests), with what a host can do; no designer is asked
        "_probe_once": "host next step",
        # leaf_test_design.py _uncollected returns it: why the probe file did not pass and which command to give, the
        # detail of a runner failure in design_leaf_tests' runner_failures (mcp_server.py result); no designer is
        # asked
        "_probed": "host next step",
        # why a sentence a designer wrote of a measured function may not be told: a reason of the refused file, in
        # the designer's feedback
        "_sentence_reasons|the sentence names a test": "test_designer refusal",
        # leaf_test_design.py design_tests: a runner failure's detail, in design_leaf_tests' runner_failures
        # (mcp_server.py result)
        "_uncollected": "host next step",
        # leaf_test_design.py _uncollected returns it for a leaf with no place a designed file is collected in: the
        # detail of the leaf's not_collected failure, with every place tried and what a host can do; no designer
        # is asked
        "_unplaced": "host next step",
        # an event of the job's record that tells what to do (execution.py _freeze_designed_tests, where the test
        # runner the command names is not installed and no designer is asked); a host follows a job by its events
        "absent_said": "host next step",
        # the detail of what compiled_untooled returns for a leaf whose language's toolchain is not there. No caller
        # reads it: execution.py _freeze_designed_tests and compiled_started ask which leaves are named, and
        # execution_readiness.py _undesigned reads missing and says it in a sentence of its own
        "compiled_untooled": "status",
        # the detail of a runner failure: no designer is asked for a leaf of another ecosystem, and the record says
        # why
        "design_tests:detail": "status",
        # leaf_test_design.py edition_answer: remedy and edition.unresolved of a trial's designed_tests.compiled
        # entry whose file builds against the original and not in a candidate's tree (check_trial.py run puts the
        # entry into the trial's record, which mcp_server capture_capability_baseline returns): which files the
        # manifest has to carry
        "edition_answer": "host next step",
        # the message of the design's event where the command starts a runner no test file is designed for
        # (execution.py _freeze_designed_tests); no designer is asked
        "form_not_designed_said": "status",
        # leaf_test_design.py _runner_answer, which trial_answer returns: the remedy of a trial's designed_tests
        # where a leaf has no place (check_trial.py run puts the answer into the trial's record, which mcp_server
        # capture_capability_baseline returns): what a host can do before it submits
        "_runner_answer": "host next step",
        # review_chat.py reply puts the review's freeze_note into the context's planning_notes; the review page shows
        # the same line
        "freeze_note": "review_chat note",
    },
    "leaf_test_validity.py": {
        # leaf_test_validity.py assess: validity's limitations; capability_verification.py
        # capture_capability_baseline returns validity
        "BY_CONTRACT": "host note",
        "COMPILED": "host note",
        "COMPILED_FIRST": "host note",
        "COMPILED_REST": "host note",
        "COMPILED_UNITS": "host note",
        "ES_BY_LEAF": "host note",
        "ES_MODULES": "host note",
        "assess:limitations": "host note",
        # kept as a knockout pair's why in the validity record: why an export was not made in time
        "ConversionExhausted": "status",
        "REMOVED_POLICY": "error",  # only raised as a ValueError by validate_policy
        # leaf_test_validity.py assess adds it to an issue's detail on how to read a survival;
        # capture_capability_baseline returns validity
        "SHARED_SURVIVAL": "host note",
        # what COMPILED and COMPILED_FIRST say after their first words: a part of the same limitations of validity
        "_COMPILED": "host note",
        # the first words of ES_MODULES, in whose place ES_BY_LEAF has its own: only its length is read, to cut them
        # off; nobody is given this copy
        "_ES_SELECTION": "code",
        # the last sentence of ES_BY_CONTRACT and ES_BY_LEAF_BY_CONTRACT, which assess gives as validity's
        # limitations where the graph contract assigns exports of a shared file to a leaf (capture_capability_baseline
        # returns validity): what is replaced in such a file
        "_ES_SHARED": "host note",
        # leaf_test_validity.py assess: the detail of the issue of a check that passed with the functions of its
        # leaf's built extension module raising, and the sentence validity's limitations hold of that knockout;
        # capture_capability_baseline returns validity
        "EXTENSION_SURVIVAL": "host note",
        "EXTENSION_PARTLY": "host note",
        "EXTENSION_NOT_KNOCKED": "host note",
        "EXTENSION_KNOCKED": "host note",
        "_GENERATOR": "code",  # statements the slowdown wraps a generator's body in
        "_GUARD": "code",  # a function the knockout adds to a knocked-out file
        # the detail of the issue leaf_knockout_not_assessable of the validity record, by the pair's reason: why no
        # knockout of the leaf reached the check
        "_NOT_ASSESSABLE": "status",
        "_SLOW": "code",  # a program the slowdown adds to a slowed file
        "_WRAPPED": "code",  # statements the slowdown wraps a function's body in
        # leaf_test_validity.py assess: an issue's detail with what to do (split the check);
        # capture_capability_baseline returns validity
        "_unread": "host next step",
        # the detail of an issue of the validity record: what a check or its knockout showed
        "assess:detail": "status",
        # leaf_test_validity.py assess: says what the weaker evidence does not show; capture_capability_baseline
        # returns validity's issues
        "assess|No knockout of this leaf's Python": "host note",
    },
    "lent_mounts.py": {
        # how the line begins that the launcher prints where it could not make its mounts; check_sandbox.py refusal
        # finds the line by it and verification.py keeps the line as the error of a check that could not be started
        "SAID": "status",
    },
    "mcp_server.py": {
        # mcp_server.py Server.call_tool ends with it the ToolError that refuses a call for an unknown parameter
        "STALE_SKILL": "host refusal",
        # mcp_server.py _discovery_cut: note of cut in the answer of discover_capabilities without an output file
        "_discovery_cut": "host note",
    },
    "node_environment.py": {
        # node_environment.py prepare: limitations of the receipt, which test_environment.py _answer returns from the
        # prepare_test_environment tool
        "LIMITATIONS": "host note",
        # node_environment.py describe: not_supported of the node block of what the propose_test_environment tool
        # returns
        "NOT_SUPPORTED": "host note",
        # node_environment.py _unnamed_root: the note, or the start of the first note, of node.installation in what
        # the propose_test_environment tool returns for a package.json that names no archive
        "NO_ARCHIVE": "host note",
        # node_environment.py _unnamed_root: in the first note of node.installation in what the
        # propose_test_environment tool returns, what a job without an installation check ends as
        "WITHOUT_INSTALLATION": "host note",
        "_IMPORT_ENTRY": "code",  # a JavaScript program, the argument of node -e in a proposed installation step
        # node_environment.py installation_steps: a note of node.installation in what the propose_test_environment
        # tool returns
        "_entry_request": "host note",
        "_lock_step": "host note",
        "installation_steps": "host note",
        # node_environment.py describe: catches this ValueError of read_project and returns its words as refused of
        # the proposal's node block (host)
        "_own_file|{name} is a symbolic link: a Node": "host note",
        "_sources": "host note",
        "_sources|The lock file {lock} is larger than": "host note",
        "_sources|{what} cannot be placed inside the": "host note",
        "_sources|{what} is a local path that": "host note",
        "_workspace_overrides|An override of pnpm-workspace.yaml": "host note",
        "_workspace_overrides|The overrides of pnpm-workspace.yaml": "host note",
        "_workspaces|The workspace pattern %r leaves": "host note",
        "read_project|The project is installed with {manager}": "host note",
        "read_project|The repository's package.json was not": "host note",
        # node_environment.py installation_steps: the notes of node.installation in what the
        # propose_test_environment tool returns for a root whose package.json names no archive (a workspace root, an
        # application): why no check is proposed, and what the host's own list is made of
        "_unnamed_root": "host note",
        # node_environment.py prepare: usage of the receipt, which test_environment.py _answer returns from the
        # prepare_test_environment tool
        "prepare": "host next step",
        # node_environment.py describe and prepare: notes of a proposed check, in the proposal's node.checks and the
        # receipt's checks (host's tools)
        "proposed_checks": "host note",
    },
    "obligations.py": {
        # capability_verification.py puts the ledger into the verification report that mcp_server.py
        # verify_capability_scope returns
        "build_obligation_ledger": "host note",
    },
    "operations.py": {
        "OPERATIONS": "code",  # lists of effect names (_policy splits them)
        # operations.py operation_identity returns it as limits; mcp_server.py operation_identity hands the result to
        # the host
        "operation_identity": "host note",
    },
    "original_checks.py": {
        # the reason recorded for a test that was set aside, in the job's original-checks record
        "DESELECTED": "status",
    },
    "original_replay.py": {
        "_HELPER": "code",  # program text written into the replayed copies of test files
        "_LOADED": "code",  # program text written into the replayed copies of test files
        "guarded": "code",  # program text written into the replayed copies of test files
    },
    "own_release_watch.py": {
        # what the issue says of each check, read and program (the words between its sentences, which are
        # entries of the catalog: shared.own_release_run.*), in the report of verify_capability_scope;
        # mcp_server.py returns it, and repair_policy.py _defect tells it to the candidate's author as
        # feedback.json candidate_defects[].detail, built again with every check under its id
        "issue": "author,host note",
    },
    "own_releases.py": {
        "_BEFORE_A_VALUE": "code",  # words of JavaScript after which a value stands
        # how the issue's detail names a file whose path is not plain, in the report of verify_capability_scope,
        # which mcp_server.py returns; its sentences are an entry of the catalog (shared.own_release.issue), and
        # repair_policy.py _defect tells them to the candidate's author as feedback.json candidate_defects[].detail
        "issue:detail": "author,host note",
        # how a finding names a specifier that it does not write out (one that is not plain, and what stands
        # behind its ? or #): part of a finding of own_releases.py findings and reach, read where those are
        "_specifier": "author,host note",
    },
    "pair.py": {
        # job_tools/pair.py local_result: a warning in the pair block of the delivery result, which a host reads with
        # the job's status
        "UNCONFIRMED": "host note",
        "machine_warnings": "host note",
    },
    "performance_claims.py": {
        "PAGE_CONTAINS": "people",  # the review page's note of what it contains (execution_server.py _review_plan)
        "PAGE_OMITS": "people",  # the review page's note of what it omits (execution_server.py _review_plan)
        # what _kept_said names as showing that a kept capability reaches nothing an author writes: words of its
        # sentence (below)
        "_SHOWN": "review_chat,host note",
        # a part of the sentence a row of ways says of a claim that is not measured: what follows its reason, with
        # what the claim's owner can still do before Submit. Handed on as the sentence is (ways, below)
        "_THEN": "review_chat,host next step",
        # the same part for a reason that excuses the claim: that the result lists it, and that this is no gap
        "_THEN:not_applicable": "review_chat,host note",
        # a part of the sentence a row of ways says of a claim that is not measured: why. Handed on as the sentence
        # is (ways, below)
        "_WHY": "review_chat,host note",
        # the three reasons that end in what the claim's owner is to do (name the leaf, or the capability, whose code
        # does the timed work): the same part, and a next step as every sentence that tells its reader what to do
        "_WHY:capability_groups_others": "review_chat,host next step",
        "_WHY:capability_questioned": "review_chat,host next step",
        "_WHY:internal_capability": "review_chat,host next step",
        # nobody is handed it today: ways gives this reason only where it is called with gpus false, and its one
        # caller, review_ways, says that a GPU can be had. It is to be listed as _WHY is once a caller passes gpus
        "_WHY:no_gpu_available": "code",
        "_claim": "error",  # only ever the message of the ValueError that refuse raises for an owner's claim
        "_committed": "error",  # a part of a fault of require, which is only ever in the message of its ValueError
        # parts of the sentence a row of ways says of a claim whose capability the job keeps as the original's.
        # Handed on as the sentence is (ways, below)
        "_kept_asked": "review_chat,host note",
        "_kept_said": "review_chat,host note",
        "differing_said": "status",  # the message of a job's queued event (execution.py submit)
        "require": "error",  # the faults are joined into the message of the ValueError that require raises
        # review_chat.py reply: the lines are planning_notes of the payload joined to the chat's prompt; the review
        # page shows them too
        "review_notes": "review_chat note",
        # the sentence a row says of one claim (said): how the job will measure it, or why not. execution_server.py
        # start_execution_review returns the rows in the review's receipt and execution.py
        # ExecutionController.with_ways in a submission's answer (performance_claims), which mcp_server.py
        # start_execution_review and submit_execution_review hand to the host. review_notes ends each claim's line
        # with the sentence, and review_chat.py reply puts those lines into planning_notes of the chat's payload;
        # the review page shows them too (execution_server.py _review_plan). (The words for a reason without a
        # sentence of its own in _WHY are a default that none of today's reasons reaches.)
        "ways": "review_chat,host note",
        # the sentence of ways for a claim whose benchmark is written in Python although most of its capability's
        # own source is of another language: it ends in what the claim's owner can do, and so is a next step
        "ways|a test designer writes its benchmark in Python: ": "review_chat,host next step",
    },
    "performance_commands.py": {
        # only ever the message of the ValueError that _carried raises for a claim's files, which _claim's refuse
        # raises again for the manifest's command claim
        "_carried": "error",
        # only ever the message of the ValueError that refuse raises for a manifest's command claim
        "_claim": "error",
        # performance_claims.py review_notes adds these lines to its own; review_chat.py reply puts them in the
        # payload's planning_notes
        "review_notes": "review_chat note",
    },
    "performance_discovery.py": {
        "EXAMPLE": "status",  # the end of a candidate's reason, which says where the line stands
        # performance_discovery.py discover_performance_claims: warnings of the result its tool returns
        # (mcp_server.py): what was not looked at
        "_listed": "host note",
        "discover_performance_claims": "host note",
        # performance_discovery.py discover_performance_claims: the reason of a candidate, which says what was found
        "_measured": "status",
        "_measured_text": "status",
        "discover_performance_claims.look": "status",
        "discover_performance_claims|a directory whose name says ": "status",
        # the end of a candidate's reason for a line of an idiom of the table (benchmark_idioms.json): how many such
        # lines of the file are listed. A status as the reason it ends: it reports, and tells its reader nothing to do
        "_idiomatic": "status",
        # only ever the message of the ValueError that _table's refuse raises when the module is loaded, for a table
        # of idioms it cannot read
        "_table": "error",
    },
    "performance_evidence.py": {
        # the words of a gap in the summary of a delivery's result (job_tools/deliver.py _summary)
        "gap_words": "status",
    },
    "probe_diagnosis.py": {
        "_WRAPPER": "code",  # the program of a check's second run, which the harness starts
    },
    "prompt_cli.py": {
        "*": "people",  # what nanolize prompts prints, and its command-line help
    },
    "prompt_text_readers.py": {
        "*": "code",  # the places and first words of this table
    },
    "prompt_texts.py": {
        "*": "people",  # titles and findings of nanolize prompts and of docs/prompts.md
    },
    "prompts/__init__.py": {
        "_table_problems": "people",  # what nanolize prompts check prints of the catalog's table of reason codes
        "_unfit": "people",  # what nanolize prompts check prints, and the stop of a job at its start, of a call an entry does not fit
        "problems": "people",  # what nanolize prompts check prints
    },
    "public_preview.py": {
        "_run_worker": "code",  # a header of an HTTP answer
    },
    "public_review.py": {
        "*": "people",  # errors and headers of the public review page's HTTP answers, shown in a browser
    },
    "public_view.py": {
        "*": "people",  # the public preview page: its notes, banner and style
    },
    "records.py": {
        "read_json": "error",  # the message of the exception
    },
    "recovered_tests.py": {
        # recovered_tests.py take_apart: a migrate test's reason; leaf_test_design.py _migrations puts it in the
        # payload's migration
        "NO_COMMAND": "test_designer note",
        # recovered_tests.py Recovery.file: a migrate test's reason; leaf_test_design.py _migrations puts it in the
        # payload's migration
        "NO_EVIDENCE": "test_designer note",
        "_FORMS": "test_designer note",
        # recovered_tests.py Recovery.file, _written: a migrate test's reason; leaf_test_design.py _migrations: the
        # payload's migration
        "Recovery": "test_designer note",
        "header": "code",  # the comment a written test file starts with, by which a later conversion knows it
        # why a check was not taken apart, in the conversion's report (recovery_skipped_checks)
        "take_apart": "status",
    },
    "report_publication.py": {
        "_git": "code",  # a setting of a git command
    },
    "report_site.py": {
        "*": "people",  # the report site: its methodology notes and blockers, read on the page
    },
    "repository.py": {
        # repository.py note_lines words a snapshot's notes with it; analysis.py inspect_repository returns them as
        # notes (mcp_server.py)
        "NOTED": "host note",
        # the message of a blocking finding of an old snapshot; capabilities.py frozen_findings and understanding.py
        # review_refusal pass it to a host
        "blocking": "host note",
        # messages of findings: the snapshot's warnings and notes, which analysis.py inspect_repository and a plan
        # (capabilities.py) return to the host
        "collect_snapshot": "host note",
        "commit_plain_tree": "code",  # the attributes file written into the exported tree's Git directory
        # analysis.py inspect_repository and capabilities.py discover_capabilities return the lines as notes; a
        # review's receipt as inventory_notes
        "note_lines": "host note",
    },
    "review_chat.py": {
        "reply": "people",  # the error the review page shows the person whose chat message got no answer
        # the same of a request for the agent's advice (advise), and what both say of a run that gave no answer
        "advise": "people",
        "_unanswered": "people",
    },
    "reviewer_report.py": {
        # reviewer_report.take: why a reviewer's report is invalid, in the result of run_agent / run_workspace_agents
        # with role reviewer (job_tools/authoring.py), which the controller's next round reads
        "*": "controller,host note",
    },
    "rewrite.py": {
        # rewrite.py integrate calls it while it saves an author's files; job_tools/authoring.py hands a ValueError
        # of that call to execution._rejection, whose message is feedback.json rejected_output
        "_include_ignored|Cannot evaluate the candidate's ignore rules": "author refusal",
        "_include_ignored|Cannot include generated files": "author refusal",
        # rewrite.py integrate puts it beside a refused path in _rejection's message, which an author gets as
        # feedback.json rejected_output; standalone_repair.py gives the message to a host as the detail of a blocked repair
        "_ini_error": "author,host refusal",
        # the message of GeneratedOutputRejected: execution.py _rejection keeps it whole for feedback.json
        # rejected_output; standalone_repair.py gives the message to a host as the detail of a blocked repair
        "_rejection": "author,host refusal",
        # the detail of a refused path in rewrite.py _rejection's message, which an author gets as feedback.json
        # rejected_output; standalone_repair.py gives the message to a host as the detail of a blocked repair
        "integrate": "author,host refusal",
        # raised by integrate; job_tools/authoring.py catches it and execution.py _rejection hands its text to the
        # author (rejected_output)
        "integrate|Generated destination is redirected": "author refusal",
        # raised by integrate; job_tools/authoring.py catches it and execution.py _rejection hands its text to the
        # author (rejected_output); standalone_repair.py gives the message to a host as the detail of a blocked repair
        "integrate|The rewrite runner produced no": "author,host refusal",
        "unresolved_event": "status",  # the message of a job's event (job_tools/authoring.py passes it to _event)
    },
    "run_dashboard.py": {
        "*": "people",  # the progress page's HTTP answers and headers, shown in a browser
    },
    "run_flow.py": {
        "*": "people",  # labels of the progress page's picture of a run
    },
    "run_reset.py": {
        "_candidate_roots": "status",  # the reason a folder was skipped, in the plan of a reset
        # an _Advice that run_reset.py reset catches and returns whole in errors, which nanolize reset prints
        "_delete_branch|a worktree this reset does not remove": "host next step",
        "_remove_worktree|its path leads through a link, so": "host next step",
        "_remove_worktree|this Git does not say whether": "host next step",
        "_ownership": "status",  # the reason a folder was skipped, in the plan of a reset
        # run_reset.py _candidate_roots: the reason of a skipped root with its remedy, in the result nanolize reset
        # prints (cli_workflow.py)
        "_ownership|a sibling folder is also named": "host next step",
        # run_reset.py plan_reset: limitations of the result nanolize reset prints, which the nanolize-run skill has
        # a host read
        "plan_reset": "host note",
        # run_reset.py reset: the line of done that says how a deleted input branch comes back; the nanolize-run
        # skill has a host relay it
        "reset": "host note",
        "reset.cancel": "status",  # a note of a step that was done
        # run_reset.py reset: a line of errors in the result nanolize reset prints, with what to do
        "reset|kept {root}: an earlier step": "host next step",
    },
    "runner_trial.py": {
        # runner_trial.py said: why a runner did not pass, in the job's event and in what nanolize try-runners prints
        "REASONS": "status",
    },
    "runners/__init__.py": {
        "UNSAFE_START": "error",  # the message of the ValueError require_safe_start raises
    },
    "runners/_agy_login.py": {
        "Keeper._look": "people",  # written to the terminal's standard error
    },
    "runners/_agy_session.py": {
        # runners/agy_author.py _call and runners/agy_controller.py _call put it before the prompt the session reads
        "OFFLINE": "author,controller,review_chat prompt part",
        # runners/_agy_session.py prepare_home writes the locked-down runner agent file every agy session loads
        "prepare_home": "author,controller,review_chat,test_designer,test_reviewer,examiner,solver,judge prompt part",
        "programs": "error",  # a line on the adapter's standard error, kept in the harness's log of the call
    },
    "runners/agy_author.py": {
        # runners/agy_author.py _call: continuation note when restarting after mid-session OAuth token expiry
        "_call|A previous attempt stopped": "author prompt part",
        # the message of the adapter's error event for the harness (_agy_session.failed)
        "_call|Antigravity session did not finish": "status",
        # runners/agy_author.py _call: the line on the session's time limit, put before the author's prompt
        "_call|Session started": "author prompt part",
        "_environment": "error",  # handed to _refuse_environment, which raises Refused with it
        # an embedded Python program (the argument of python -c)
        "_environment|import json, sys; print(json.dumps(": "code",
        "_link_dependencies": "error",  # handed to _refuse_environment, which raises Refused with it
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/agy_controller.py": {
        # runners/agy_controller.py _call puts it before the prompt; the adapter serves a job's rounds and review_chat
        "HAND_IN": "controller,review_chat prompt part",
        # runners/agy_controller.py _call: continuation notes when resuming after mid-session OAuth or transient interruption
        "_call|A previous attempt stopped": "controller,review_chat prompt part",
        "_call|Prior attempt stopped early": "controller,review_chat prompt part",
        # runners/agy_controller.py _call: the reminder after the prompt for a second session
        "_call|\nYour previous final message": "controller,review_chat prompt part",
        # the message of the adapter's error event for the harness (_agy_session.failed)
        "_call|Antigravity session did not return": "status",
        # runners/agy_controller.py _call: the time line before the prompt
        "_call|Round started": "controller,review_chat prompt part",
        "main": "people",  # the program name and description in the adapter's command-line help
    },
    "runners/agy_role.py": {
        # runners/agy_role.py _call appends it to the prompt from stdin; the adapter serves the roles that answer
        # with one JSON object
        "_call": "test_designer,test_reviewer,examiner,solver,judge prompt part",
        # the message of the adapter's error event for the harness (_agy_session.failed)
        "_call|Antigravity session did not write": "status",
        "main": "people",  # the program description in the adapter's command-line help
    },
    "runners/_claude_login.py": {
        "Keeper._look": "people",  # written to the terminal's standard error
    },
    "runners/_claude_session.py": {
        # runners/claude_author.py _call and runners/claude_controller.py _call put it before the prompt the session
        # reads
        "OFFLINE": "author,controller,review_chat prompt part",
        "programs": "error",  # a line on the adapter's standard error, kept in the harness's log of the call
    },
    "runners/claude_author.py": {
        # the message of the adapter's error event for the harness (_claude_session.failed)
        "_call|Claude session did not finish": "status",
        # runners/claude_author.py _call: the line on the session's time limit, put before the author's prompt
        "_call|Session started": "author prompt part",
        "_environment": "error",  # handed to _refuse_environment, which raises Refused with it
        # an embedded Python program (the argument of python -c)
        "_environment|import json, sys; print(json.dumps(": "code",
        "_link_dependencies": "error",  # handed to _refuse_environment, which raises Refused with it
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/claude_controller.py": {
        # runners/claude_controller.py _call puts it before the prompt; the adapter serves a job's rounds and a
        # review's chat (review_chat.runner)
        "HAND_IN": "controller,review_chat prompt part",
        # runners/claude_controller.py _call: the reminder after the prompt for a second session
        "_call|\nYour previous final message": "controller,review_chat prompt part",
        # the message of the adapter's error event for the harness (_claude_session.failed)
        "_call|Claude session did not return": "status",
        # runners/claude_controller.py _call: the time line before the prompt
        "_call|Round started": "controller,review_chat prompt part",
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/claude_role.py": {
        # runners/claude_role.py _call appends it to the prompt from stdin; the adapter serves the roles that answer
        # with one JSON object
        "_call": "test_designer,test_reviewer,examiner,solver,judge prompt part",
        # the message of the adapter's error event for the harness (_claude_session.failed)
        "_call|Claude session did not write": "status",
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/_pi_session.py": {
        "programs": "error",  # a line on the adapter's standard error, kept in the harness's log of the call
    },
    "runners/pi_author.py": {
        # runners/pi_author.py _call: the time line before the prompt
        "_call|Session started": "author prompt part",
    },
    "runners/pi_controller.py": {
        # runners/pi_controller.py _call: the reminder after the prompt for a second session
        "_call|\nYour previous final message": "controller,review_chat prompt part",
        # the message of the adapter's error event for the harness (_pi_session.failed)
        "_call|Pi session did not return": "status",
        # runners/pi_controller.py _call: the time line before the prompt
        "_call|Round started": "controller,review_chat prompt part",
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/pi_role.py": {
        # runners/pi_role.py _call appends it to the prompt from stdin; the adapter serves the roles that answer
        # with one JSON object
        "_call": "test_designer,test_reviewer,examiner,solver,judge prompt part",
        # the message of the adapter's error event for the harness (_pi_session.failed)
        "_call|Pi session did not write": "status",
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/_omp_session.py": {
        "programs": "error",  # a line on the adapter's standard error, kept in the harness's log of the call
    },
    "runners/omp_author.py": {
        # runners/omp_author.py _call: the time line before the prompt
        "_call|Session started": "author prompt part",
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/omp_controller.py": {
        # runners/omp_controller.py _call: the reminder after the prompt for a second session
        "_call|\nYour previous final message": "controller,review_chat prompt part",
        # the message of the adapter's error event for the harness (_omp_session.failed)
        "_call|OMP session did not return": "status",
        # runners/omp_controller.py _call: the time line before the prompt
        "_call|Round started": "controller,review_chat prompt part",
        "main": "people",  # the program name in the adapter's command-line help
    },
    "runners/omp_role.py": {
        # runners/omp_role.py _call appends it to the prompt from stdin; the adapter serves the roles that answer
        # with one JSON object
        "_call": "test_designer,test_reviewer,examiner,solver,judge prompt part",
        # the message of the adapter's error event for the harness (_omp_session.failed)
        "_call|OMP session did not write": "status",
        "main": "people",  # the program name in the adapter's command-line help
    },
    "scope_baseline.py": {
        # why a kept TypeScript or JavaScript file was not read to its end: the reason of an unread file in the
        # record of a job's scope baseline (scope_baseline.py strip's unread_why, job_tools/freeze.py)
        "_not_closed": "status",
        # why a kept TypeScript or JavaScript file was not read: the reason of an unread file in the record of a
        # job's scope baseline (scope_baseline.py strip's unread_why, job_tools/freeze.py)
        "strip_es_file:why": "status",
    },
    "scope_check.py": {
        # scope_check.py _closing adds it to the remedy of closing where its capabilities bring far more files than
        # the kept code loads: cut the capabilities by what is needed; in the scope_check of
        # mcp_server.plan_capabilities' answer and of a review's receipt
        "CLOSING_COARSE": "host next step",
        # scope_check.py _closing ends the remedy of closing with it where capabilities listed as dropped are kept: in
        # the scope_check of mcp_server.plan_capabilities' answer and of a review's receipt
        "CLOSING_DROPPED": "host next step",
        # scope_check.py _closing ends the remedy of closing with it where findings are left: in the scope_check of
        # mcp_server.plan_capabilities' answer and of a review's receipt
        "CLOSING_OPEN": "host next step",
        # scope_check.py _closing: the remedy of closing (keep these capabilities, selected or carried) in the
        # scope_check of mcp_server.plan_capabilities' answer and of a review's receipt
        "CLOSING_REMEDY": "host next step",
        # scope_check.py _closing adds it to the remedy of closing where its capabilities bring far more files than
        # the kept code is known to load and retained checks name no test file: keep them whole, or name the test
        # files; in the scope_check of mcp_server.plan_capabilities' answer and of a review's receipt
        "CLOSING_UNNAMED": "host next step",
        # scope_check.py _closing adds it to the remedy of closing where the kept code itself loads more than half of
        # the source files: no cut helps, a thinner scope does; in the scope_check of mcp_server.plan_capabilities'
        # answer and of a review's receipt
        "CLOSING_WIDE": "host next step",
        # scope_check.py _remedies: remedies of the scope_check in mcp_server.plan_capabilities' answer and in a
        # review's receipt
        "ES_GUARDED": "host next step",
        "ES_GUARDED_REMEDY": "host next step",
        "ES_INDEX_REMEDY": "host next step",
        "GUARDED_REMEDY": "host next step",
        "REMEDIES": "host next step",
        "REMEDIES_WITHOUT_INDEX": "host next step",
        "RUNNER_REMEDY": "host next step",
        # scope_check.py _remedies ends the remedy of unreachable_resources with it where a file goes with
        # capabilities that are kept whole: in the scope_check of mcp_server.plan_capabilities' answer and of a
        # review's receipt
        "KEPT_WITH_REMEDY": "host next step",
        # scope_check.py _remedies ends the remedy of unreachable_resources with it where a file beside the source of
        # written capabilities is lent to no call: in the scope_check of mcp_server.plan_capabilities' answer and of
        # a review's receipt
        "NOT_LENT_REMEDY": "host next step",
        # scope_check.py attach: not_written of the scope_check in the answer mcp_server.plan_capabilities returns
        "NO_STATE_ROOT": "host note",
        "STATE_ROOT_IN_REPOSITORY": "host note",
        # execution_server.py catches ScopeBlocked at Submit and answers with its text, which submit_execution_review
        # hands to the host
        "ScopeBlocked.__init__": "host refusal",
        "_read_index": "code",  # SQL queries of the structure index
        "_why": "status",  # why the check or the write of its report failed: reason / not_written of a result
        # scope_check.py ScopeBlocked puts these words into the refusal of a Submit; started_anyway into a job's event
        "blocking": "host refusal",
        "started_anyway": "status",  # the message of a job's queued event (execution.py submit)
        "summary": "people",  # execution_server.py: scope_note, a line among the notes of the review page
    },
    "scope_summary.py": {
        # report_site.py _build puts it into the report's data (size_attribution, methodology), which the report page
        # shows
        "token_attribution": "people",
    },
    "session_commands.py": {
        # job_tools/pair.py session_commands: not_read in the pair block of the delivery result, which a host reads
        # with the job's status
        "_some": "host note",
        "read": "host note",
        "sessions": "host note",
    },
    "source_reference.py": {
        "REMOVED": "error",  # only the message of the ValueError that refuse_setting raises
    },
    "standalone_repair.py": {
        "_bounded_action": "code",  # the program a child interpreter is started with
    },
    "scopes.py": {
        # the message of the UnknownRule that refuses a plan whose `scopes` name a rule this version does not have
        # (scopes._scopes), and of the ValueError of capabilities, where a plan is read again; a host reads it as the
        # error of the tool it called, and as the reason of a stopped job's next step (job_debug.py describe)
        "unknown_rule": "error",
    },
    "stop.py": {
        # stop.py stop_processes appends it to the summary that the stop_nanolize_processes tool returns (mcp_server)
        "JOBS_CANCELLED": "host note",
        "stop_processes": "status",  # the summary of what was stopped
    },
    "strategies/advice.py": {
        # strategies/advice.py: the reason of the advised step, which a controller reads in advice.step.params.reason
        # of its round's context
        "LAYER": "controller note",
        # strategies/advice.py: the same reason where the owner's parallel mode is on and the step's group is no layer
        "GROUPED": "controller note",
        # strategies/advice.py: the reason of the advised step, which a controller reads in advice.step.params.reason
        # of its round's context
        "REPAIRS": "controller note",
        "_preliminary": "controller note",
        # job_tools/authoring.py spend raises Refused(size_only(...)): the reason of a blocked optimization call
        "SIZE_ONLY": "controller,host refusal",
        # the message of the exception a Stop carries; a controller is told the stop's kind only (controller._named)
        "_advised": "error",
        "_freeze": "error",
    },
    "strategies/controller.py": {
        # strategies/controller.py _refused: the errors consult renders into controller.correction for the second
        # answer; a host reads it in the decision's record (job_debug.py describe, the job_state tool) or in the
        # journal (job_tools/history.py view)
        "ANSWER_FORM": "controller,host refusal",
        "_refused": "controller,host refusal",
        # strategies/controller.py _concealed raises it; parse puts it into the answer's errors (the correction) and
        # the dropped call's reason; a host reads it in the decision's record (job_debug.py describe, the job_state
        # tool) or in the journal (job_tools/history.py view)
        "CONCEALED": "controller,host refusal",
        # strategies/controller.py parse: why a call of a tool that is not in the tools table is invalid (errors,
        # correction, receipt); a host reads it in the decision's record (job_debug.py describe, the job_state tool)
        # or in the journal (job_tools/history.py view)
        "HIDDEN_TOOLS": "controller,host refusal",
        # strategies/controller.py hidden_tools: parse's reason for a call of a tool a draft job's table leaves out;
        # a host reads it in the decision's record (job_debug.py describe, the job_state tool) or in the journal
        # (job_tools/history.py view)
        "NOT_IN_A_DRAFT": "controller,host refusal",
        "NOT_MEASURED_IN_A_DRAFT": "controller,host refusal",
        # strategies/controller.py _receipt: the reason of a call that did not run, journaled and shown in the next
        # round's last_results; a host reads it in the decision's record (job_debug.py describe, the job_state tool)
        # or in the journal (job_tools/history.py view)
        "NOT_TRIGGERED": "controller,host refusal",
        "NO_CANDIDATE": "controller,host refusal",
        "UNRESOLVED": "controller,host refusal",
        # strategies/controller.py _definition: the note of a tool in the tools table of every round's context
        "NO_DELIVERY_CHECKS": "controller note",
        "UNATTENDED": "controller note",
        # the reason of a skipped call's receipt, as NO_CANDIDATE (36 characters: listed as a sentence of a declared
        # constant); a host reads it in the decision's record (job_debug.py describe, the job_state tool) or in the
        # journal (job_tools/history.py view)
        "SKIPPED": "controller,host refusal",
        # strategies/controller.py _references raises it; parse puts it into the answer's errors (the correction) and
        # the dropped call's reason; a host reads it in the decision's record (job_debug.py describe, the job_state
        # tool) or in the journal (job_tools/history.py view)
        "SPECULATED": "controller,host refusal",
        # strategies/controller.py _brief: the line _lean puts in place of an instruction text in the context's
        # last_results and workspaces
        "_brief": "controller note",
        # strategies/controller.py parse catches it: the reason of an invalid call, in the answer's errors (the
        # correction) and in its receipt; a host reads it in the decision's record (job_debug.py describe, the
        # job_state tool) or in the journal (job_tools/history.py view)
        "_condition|when is null or an object with call": "controller,host refusal",
        "_condition|when.call is {…}, but a condition": "controller,host refusal",
        "_condition|when.outcome is a list of 1 to 10": "controller,host refusal",
        "_references|reference {value} names call": "controller,host refusal",
        "_references|reference {value}: call {…} ({tool})": "controller,host refusal",
        "parse|arguments_json must encode a JSON": "controller,host refusal",
        "parse|request_id is 1 to 100 letters": "controller,host refusal",
        "parse|request_id {request_id} names an earlier": "controller,host refusal",
        # strategies/controller.py _fate: the reason of a skipped call's receipt (_walk, _receipt), in last_results;
        # a host reads it in the decision's record (job_debug.py describe, the job_state tool) or in the journal
        # (job_tools/history.py view)
        "_fate": "controller,host refusal",
        # strategies/controller.py _follow: what is wrong with an answer's follow; _judged puts it into the errors
        # the correction quotes; a host reads it in the decision's record (job_debug.py describe, the job_state tool)
        # or in the journal (job_tools/history.py view)
        "_follow": "controller,host refusal",
        # strategies/controller.py _judged: the errors of a refused answer, in the correction (_refused) and in
        # previous_rounds of the next context; a host reads it in the decision's record (job_debug.py describe, the
        # job_state tool) or in the journal (job_tools/history.py view)
        "_judged": "controller,host refusal",
        "_message": "status",  # the message of a round's controller event (execution._event in consult)
        # strategies/controller.py _runnable: the reason of the receipt of a call whose request id is already
        # recorded; a host reads it in the decision's record (job_debug.py describe, the job_state tool) or in the
        # journal (job_tools/history.py view)
        "_runnable": "controller,host refusal",
        # strategies/controller.py parse: an invalid or dropped call's reason, in the answer's errors (the
        # correction) and in its receipt; a host reads it in the decision's record (job_debug.py describe, the
        # job_state tool) or in the journal (job_tools/history.py view)
        "parse": "controller,host refusal",
    },
    "test_environment.py": {
        # test_environment.py _next_step: next_step of what the propose_test_environment tool returns (mcp_server.py)
        "ALSO_NODE": "host next step",
        "GIT_DEPENDENCIES": "host next step",
        "NODE_REFUSED": "host next step",
        "NOTHING_TO_PREPARE": "host next step",
        "PREPARE_NODE": "host next step",
        "PREPARE_PYTHON": "host next step",
        "_METADATA_PROBE": "code",  # a Python program run with -c by the environment's interpreter
        # test_environment.py _answer: next_step of what the prepare_test_environment tool returns while the
        # installation runs
        "_answer": "host next step",
        # test_environment.py propose_test_environment: problems of an entry of other_ecosystems in what its tool
        # returns (mcp_server.py)
        "_node_project": "host note",
        # test_environment.py _prepare: limitations of the receipt, which _answer returns from the
        # prepare_test_environment tool
        "_prepare": "host note",
        # test_environment.py _prepare: usage of the receipt, which _answer returns from the prepare_test_environment
        # tool
        "_prepare:usage": "host next step",
        # a comment at the head of the lock file, which pip reads
        "_prepare|# Package indexes a caller named": "code",
        "_python_version": "code",  # a Python program run with -c by the base interpreter
        "_visible_modules": "code",  # a Python program run with -c by the environment's interpreter
        # test_environment.py propose_test_environment: notes and limitations of the proposal its tool returns
        # (mcp_server.py)
        "propose_test_environment": "host note",
    },
    "token_count.py": {
        # token_count.py render: the lines nanolize count-tokens prints, which rewrite.py author_prompt tells an
        # author to run
        "render": "author note",
    },
    "trajectory.py": {
        "*": "people",  # the trajectory document and its Markdown summary, made for a person (nanolize trajectory)
    },
    "trajectory_cli.py": {
        "*": "people",  # what nanolize trajectory prints
    },
    "tripwire.py": {
        "PLUGIN": "code",  # the pytest plugin the verifier writes beside a run's report
    },
    "ts_diagnostics.py": {
        # ts_diagnostics.py for_author tells the matched sentence as an error's message; rewrite.py safe_feedback
        # puts it into feedback.json
        "TEMPLATES": "author feedback",
        "_WORDS": "code",  # the closed vocabulary a quoted type is held against: a list of names
    },
    "understanding.py": {
        # understanding.py _unbound: next_step of an unbound answer, which mcp_server.bind_understanding returns
        "NEXT_STEPS": "host next step",
        "_REBUILD": "host next step",
        "_UNBOUND": "host next step",
        # the names of the headers of the C and C++ standard libraries, which include_rule holds an include's name
        # against: a list of names
        "STANDARD_HEADERS": "code",
        "_REBUILT_KNOWLEDGE": "error",  # only ever raised as a ValueError's message
        # the detail of an answer that says why the call did not do what was asked (nothing is bound); the host reads
        # it with the answer's next_step
        "_prepared": "host refusal",
        "bind_understanding": "host refusal",
        "_read_index": "code",  # SQL queries of the structure index
        # the detail of an answer that says why the call did not do what was asked (the index cannot be bound); the
        # host reads it with the answer's next_step
        "_refused_by_sqlite": "host refusal",
        # understanding.py bind_understanding: diagnostics of the understanding block a plan carries
        # (mcp_server.plan_capabilities)
        "bind_understanding:message": "host note",
        # only ever raised as a ValueError's message (normalize_understanding, callers of knowledge.earlier_version)
        "earlier_block": "error",
    },
    "untested.py": {
        # the note the job writes into the manifest for a capability it kept itself; compared by value
        "NOTE": "status",
    },
    "verification.py": {
        # verification.py capture_baseline and verify_repository return it as limitations; mcp_server.py tools of
        # those names hand the result to the host
        "LIMITATIONS": "host note",
        # unverified_comparison_issues: why checks stay unverified and are no evidence, in the issues of the report
        # mcp_server.py verify tools return
        "UNVERIFIED_REASONS": "host note",
        "_READS": "code",  # the program a step's launcher starts to read the step's own program from a descriptor
        # issue details in a baseline or a verification report: what happened while checks ran
        "_capture_issues": "status",
        "_elsewhere": "code",  # the program that starts a build tool in the build's own directory
        # raised as LinkedInputs or ValueError; the same function keeps the words as the error of a fingerprint record
        "_input_fingerprint": "error",
        # the standard error, or the error, of the result of a designed check of a compiled language whose build gave
        # no program: a job's record of the check holds it, a trial shows it to a host beside its remedy (shown), and
        # no author's feedback carries a check's output (repair_policy tells the types and places of it, never its
        # text)
        "_not_built": "status",
        # the error of the result of such a check that could not be launched (a program of the build was ended for
        # a limit, the runner of the designed files could not do its work): the same readers
        "_run_compiled": "status",
        # the error of a step's result whose launcher left no record of the step: the record of the check
        "_run_process": "status",
        "_verification_inputs": "error",  # only raised (ValueError, LinkedInputs)
        # the detail of the issue environment_changed in the report of verify_repository and verify_capability_scope:
        # which checks, variables and parts of the environment's record differ from the baseline's, by their names
        "environment_difference": "status",
        # the same detail's sentence for a baseline that holds no record per variable, with the remedy (capture it
        # again); mcp_server.py returns the report (standalone_repair)
        "environment_difference|The baseline keeps no record per variable": "host next step",
        "launcher_config_issues": "status",  # an issue's detail in a verification report: says what changed
        # issue detail with a remedy in the report of verify_repository and verify_capability_scope; mcp_server.py
        # returns the report (standalone_repair)
        "machinery_issue": "host next step",
        # issues of a baseline that say how its checks' later results read (unverified, no regression); mcp_server.py
        # capture tools return them
        "observe_baseline": "host note",
        # an issue's detail: what the checks changed
        "observe_baseline|Checks changed their frozen verification": "status",
        "runner_config_issues": "status",  # an issue's detail in a verification report: says what differs
        # the standard error of the result of a check that started no program because the candidate was not built:
        # the job's record of the check and the comparison's report hold it, and no author's feedback carries a
        # check's output (what the build said is told once, by the job: job_tools/freeze.py unbuilt_told)
        "unbuilt_result": "status",
        "verify_repository": "status",  # issue details of the comparison's report: what changed or was incomplete
        # issue detail with a remedy in verify_repository's report; mcp_server.py verify_repository returns it
        # (standalone_repair.verify_and_repair)
        "verify_repository|Checks refer to the original repository": "host next step",
    },
    "verification_bundle.py": {
        "_prefixes": "code",  # a program given to the interpreter
        # execution_server.py start_execution_review returns the sentences as bundle_notes of the receipt
        # (_bundle_notes); mcp_server.py hands it to the host
        "export_refusals": "host note",
        # written into the bundle file alone (the payload's limitations); neither the export's answer nor the
        # bundle's verification repeats it
        "export_verification_bundle": "unknown note",
    },
    "workflow.py": {
        # workflow.py check_installation / create_run_report: limitations of the report the check_installation and
        # create_run_report tools return (mcp_server.py)
        "*": "host note",
        "NO_PLAN": "error",  # only ever raised as a ValueError's message (capability_plan, _identity)
    },
}
