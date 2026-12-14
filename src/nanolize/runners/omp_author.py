# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For OMP only: the author of a nanolize job as fresh, sandboxed, headless OMP sessions.

    python -P -m nanolize.runners.omp_author --settings FILE

Matches the harness contract of ``claude_author`` (execution._run_runner): the prompt arrives on
stdin, the working directory is the authoring workspace, and stdout emits normalized ``result``,
``nanolize.usage``, ``nanolize.reference`` and ``error`` events.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import _omp_session as session
from . import claude_author, lent_references

DEADLINE = claude_author.DEADLINE
EARLY = claude_author.EARLY
SHORTEST = claude_author.SHORTEST
GRACE = claude_author.GRACE


def _seconds(own):
    return claude_author._seconds(own)


def _environment(own, workspace, settings):
    return claude_author._environment(own, workspace, settings)


def _require_interpreter(settings, workspace, shown):
    return claude_author._require_interpreter(settings, workspace, shown)


def _result_line(found):
    return claude_author._result_line(found)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -P -m nanolize.runners.omp_author",
                                     description="Run a nanolize author call as headless OMP (OMP only).")
    parser.add_argument("--settings", required=True, help="the adapters' settings file (JSON)")
    options = parser.parse_args(argv)
    try:
        session.started_safely()
        return _call(session.load(options.settings, "author"))
    except session.Refused as error:
        return session.refuse(error)


def _call(settings):
    own = settings["author"]
    found = session.programs(settings)
    workspace = Path.cwd().resolve()
    opening = session.prefix(own["prompt_prefix"], "author")
    shown, first = _environment(own, workspace, settings)
    _require_interpreter(settings, workspace, shown)
    command = session.sandbox(settings, workspace, found, shown=shown) + session.command(settings, own["tools"], found)
    environment = session.environment(settings, "author", workspace, [first] if first else [])
    prompt = sys.stdin.read()
    session.end_with_session()
    started, seconds = time.monotonic(), _seconds(own)
    deadline = None if seconds is None else started + seconds
    total, sessions, complete, succeeded, code, said, model = session.no_tokens(), [], True, False, 1, None, None
    lent, opened = lent_references(workspace), set()
    with session.record(settings) as directory:
        session.describe(directory, settings, adapter="author", workspace=str(workspace), tools=own["tools"],
                         limit=seconds, processes=session.apart(settings, found))
        for attempt in range(1, own["attempts"] + 1):
            left = None if deadline is None else max(SHORTEST, deadline - time.monotonic())
            clock = "" if left is None else time.strftime(
                "Session started %Y-%m-%d %H:%M:%S UTC; hard wall-clock limit "
                + session.within(left - session.reserve(left, EARLY)) + ".\n", time.gmtime())
            text = opening + clock + session.OFFLINE + prompt
            if attempt == 1:
                session.write(directory / "prompt.txt", text)
            log = directory / ("events.jsonl" if attempt == 1 else "events-retry%d.jsonl" % (attempt - 1))
            code, stopped = session.run(command, workspace, text, log, left, grace=GRACE, env=environment,
                                        cli=found[session.CLI])
            parsed = session.read(log, lent)
            opened |= parsed["opened"]
            succeeded = session.finished(code, parsed["result"])
            model, said = parsed["model"] or model, parsed["said"]
            session.add(total, parsed["counts"])
            if parsed["from_result"] or any(parsed["counts"].values()):
                session.say(_result_line(parsed))
            complete = complete and parsed["from_result"]
            sessions.append({"attempt": attempt, "exit_code": code, "succeeded": succeeded, "timed_out": stopped,
                             "subtype": (parsed["result"] or {}).get("subtype"),
                             "turns": (parsed["result"] or {}).get("num_turns"),
                             "cost_usd": (parsed["result"] or {}).get("total_cost_usd"), "model": parsed["model"]})
            if succeeded or stopped or attempt == own["attempts"] or (
                    deadline is not None and deadline - time.monotonic() < own["retry_pause"] + 2 * EARLY):
                break
            time.sleep(own["retry_pause"])
        if complete and session.usage(total)["input_tokens"]:
            session.say_usage(total)
        if lent:
            session.say_opened(len(opened))
        if not succeeded:
            session.failed("OMP session did not finish successfully", said)
        status = 0 if succeeded else (code or 1)
        session.write(directory / "result.json", json.dumps({
            "exit_code": status, "seconds": time.monotonic() - started, "sessions": sessions, "model": model,
            "usage": session.usage(total), "usage_complete": complete, **session.totals(sessions)}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
