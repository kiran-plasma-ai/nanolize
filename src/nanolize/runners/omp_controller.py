# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""For OMP only: the controller of a nanolize job as a fresh, sandboxed, headless OMP session.

    python -P -m nanolize.runners.omp_controller --settings FILE RESULT_PATH SCHEMA_PATH

Matches the harness contract of ``claude_controller`` (effort_runner.run_agent): the round's prompt
arrives on stdin, the workspace is mounted read-only, the final assistant message's JSON object is
saved to RESULT_PATH, and stdout emits normalized ``nanolize.usage``, ``turn.completed`` and
``error`` events.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

from . import _omp_session as session
from . import claude_controller

EARLY = claude_controller.EARLY
SHORTEST = claude_controller.SHORTEST
GRACE = claude_controller.GRACE
DEFAULT = claude_controller.DEFAULT
AGAIN = claude_controller.AGAIN
HAND_IN = claude_controller.HAND_IN
usable = claude_controller.usable
answer_of = claude_controller.answer_of
_required = claude_controller._required


def main(argv=None):
    return session.answering(argv, "python -P -m nanolize.runners.omp_controller",
                             "Run a nanolize controller round as headless OMP (OMP only).", "controller", _call)


def _call(settings, result_path, schema_path):
    own = settings["controller"]
    found = session.programs(settings)
    try:
        schema = json.loads(schema_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        schema = None
    if not isinstance(schema, dict):
        raise session.Refused("The answer's JSON schema cannot be read: " + str(schema_path))
    workspace = Path.cwd().resolve()
    opening = session.prefix(own["prompt_prefix"], "controller")
    command = (session.sandbox(settings, workspace, found, writable=False, covered=[result_path.parent])
               + session.command(settings, own["tools"], found))
    environment = session.environment(settings, "controller", workspace)
    prompt = sys.stdin.read()
    session.end_with_session()
    started = time.monotonic()
    limits = [limit for limit in (own["timeout"], session.limit(session.request(result_path), None)) if limit is not None]
    allowed = min(limits) if limits else DEFAULT
    deadline = started + allowed - session.reserve(allowed, EARLY)
    clock = time.strftime("Round started %Y-%m-%d %H:%M:%S UTC; answer within "
                          + session.within(max(allowed - 120, allowed / 2)) + ".\n", time.gmtime())
    total, counted, sessions, complete, answer, code, said, model = session.no_tokens(), [], [], True, None, 1, None, None
    reminder = ""
    with session.record(settings) as directory:
        session.describe(directory, settings, adapter="controller", role=session.request(result_path).get("role"),
                         workspace=str(workspace), tools=own["tools"], limit=allowed, result_path=str(result_path),
                         processes=session.apart(settings, found))
        for attempt in (1, 2):
            text = opening + HAND_IN + clock + session.OFFLINE + prompt + reminder
            if attempt == 1:
                session.write(directory / "prompt.txt", text)
            log = directory / ("events.jsonl" if attempt == 1 else "events-retry1.jsonl")
            code, stopped = session.run(command, workspace, text, log, max(SHORTEST, deadline - time.monotonic()),
                                        grace=GRACE, env=environment, cli=found[session.CLI])
            parsed = session.read(log)
            ended = session.finished(code, parsed["result"])
            model, said = parsed["model"] or model, parsed["said"]
            session.add(total, parsed["counts"])
            counted.append(parsed["counts"])
            complete = complete and parsed["from_result"]
            answer = answer_of(parsed["result"].get("result"), schema) if ended else None
            sessions.append({"attempt": attempt, "exit_code": code, "finished": ended, "timed_out": stopped,
                             "answer": answer is not None, "turns": (parsed["result"] or {}).get("num_turns"),
                             "cost_usd": (parsed["result"] or {}).get("total_cost_usd"), "model": parsed["model"]})
            if answer is not None or stopped or deadline - time.monotonic() < AGAIN:
                break
            if not ended:
                # Retry once on transient unrecovered runner/API failure (not timeout).
                time.sleep(min(10, max(1, deadline - time.monotonic() - AGAIN)))
                continue
            keys = ", ".join('"' + key + '"' for key in _required(schema))
            reminder = ("\nYour previous final message was not one JSON object" + (" with " + keys if keys else "")
                        + ". Answer again with exactly that object and nothing else.\n")
        if answer is not None:
            session.write(result_path, json.dumps(answer))
            session.write(directory / "answer.json", json.dumps(answer, indent=1))
        if complete and session.usage(total)["input_tokens"]:
            session.say_usage(total)
        elif not complete:
            for counts in counted:
                if any(counts.values()):
                    session.say_counted(counts)
        if answer is None:
            session.failed("OMP session did not return a usable answer", said)
        status = 0 if answer is not None else (code or 1)
        session.write(directory / "result.json", json.dumps({
            "exit_code": status, "seconds": time.monotonic() - started, "sessions": sessions, "model": model,
            "usage": session.usage(total), "usage_complete": complete, **session.totals(sessions)}))
    return status


if __name__ == "__main__":
    raise SystemExit(main())
