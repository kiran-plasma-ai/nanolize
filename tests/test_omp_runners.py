# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""The OMP adapters that ship with nanolize (nanolize.runners.omp_*)."""
from __future__ import annotations

import json
import os
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import nanolize
from nanolize import confinement, execution, pair
from nanolize.runners import _omp_session as session
from nanolize.runners import omp_author, omp_controller, omp_role

SRC = str(Path(nanolize.__file__).resolve().parents[1])

OMP_STUB = r'''#!%s
import json, os, re, sys
from pathlib import Path
if sys.argv[1:] == ["auth", "export"]:
    print('{"credentials": []}')
    raise SystemExit(0)
if sys.argv[1:] == ["auth", "import", "-"]:
    sys.stdin.read()
    Path(os.environ["PI_CODING_AGENT_DIR"], "agent.db").write_bytes(b"imported-db")
    raise SystemExit(0)
here = Path(__file__).resolve().parent
plan = json.loads((here / "plan.json").read_text())
counter = here / "count"
number = int(counter.read_text()) + 1 if counter.exists() else 1
counter.write_text(str(number))
step = plan[min(number, len(plan)) - 1]
prompt = sys.stdin.read()
schema = re.search(r"JSON schema in the file (\S+) to the file (\S+) \(create it", prompt)
with (here / "calls.jsonl").open("a") as stream:
    stream.write(json.dumps({
        "argv": sys.argv[1:], "cwd": os.getcwd(), "prompt": prompt,
        "env_pi_dir": os.environ.get("PI_CODING_AGENT_DIR"),
        "env_pi_offline": os.environ.get("PI_OFFLINE"),
        "schema": Path(schema.group(1)).read_text() if schema else None,
    }) + "\n")
for line in step.get("events", []):
    print(line if isinstance(line, str) else json.dumps(line), flush=True)
if "answer" in step and schema:
    Path(schema.group(2)).write_text(
        step["answer"] if isinstance(step["answer"], str) else json.dumps(step["answer"])
    )
sys.exit(step.get("exit", 0))
''' % sys.executable

BWRAP_STUB = r'''#!%s
import json, os, sys
from pathlib import Path
arguments, here = sys.argv[1:], Path(__file__).resolve().parent
if arguments == ["--version"]:
    raise SystemExit(0)
takes = {"--ro-bind": 2, "--bind": 2, "--dev": 1, "--dev-bind": 2, "--proc": 1, "--tmpfs": 1, "--remount-ro": 1,
         "--unshare-pid": 0, "--unshare-ipc": 0, "--chdir": 1, "--die-with-parent": 0}
at = 0
while at < len(arguments) and arguments[at] in takes:
    at += 1 + takes[arguments[at]]
if arguments[at + 1:] == ["--version"]:
    raise SystemExit(0)
with (here / "bwrap.jsonl").open("a") as stream:
    stream.write(json.dumps(arguments) + "\n")
os.execvp(arguments[at], arguments[at:])
''' % sys.executable


def _assistant_event(text, *, model="gpt-test", provider="prov", stop="stop", error=None,
                     inp=100, out=25, cache_read=10, cache_write=5, cost=0.01):
    msg = {
        "role": "assistant",
        "content": [{"type": "text", "text": text}] if text is not None else [],
        "provider": provider,
        "model": model,
        "stopReason": stop,
        "usage": {
            "input": inp, "output": out, "cacheRead": cache_read, "cacheWrite": cache_write,
            "totalTokens": inp + out + cache_read + cache_write,
            "cost": {"total": cost},
        },
    }
    if error is not None:
        msg["errorMessage"] = error
    return {"type": "message_end", "message": msg}


def _make_stub_bin(root: Path):
    bindir = root / "bin"
    bindir.mkdir()
    for name, body in (("omp", OMP_STUB), ("bwrap", BWRAP_STUB)):
        p = bindir / name
        p.write_text(body, encoding="utf-8")
        p.chmod(0o755)
    return bindir


def _run_adapter(module_name, args, *, cwd, env):
    cmd = [sys.executable, "-P", "-c",
           f"import sys; sys.path.insert(0, {SRC!r}); from nanolize.runners import {module_name} as m; raise SystemExit(m.main(sys.argv[1:]))",
           *args]
    return subprocess.run(cmd, cwd=str(cwd), env=env, input="Task instructions\n",
                          text=True, capture_output=True, timeout=30)


class OmpSessionConfigTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nanolize-omp-test-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_load_defaults_and_validation(self):
        cfg = self.root / "omp.json"
        cfg.write_text(json.dumps({"model": "prov/demo", "effort": "xhigh"}))
        loaded = session.load(cfg, "author")
        self.assertEqual(loaded["model"], "prov/demo")
        self.assertEqual(loaded["effort"], "xhigh")
        self.assertEqual(loaded["sandbox"], "bwrap")
        self.assertEqual(loaded["author"]["tools"], "bash,read,edit,write")
        self.assertEqual(loaded["controller"]["tools"], "bash,read")
        self.assertEqual(loaded["role"]["tools"], "bash,read,write")
        for module in (omp_author, omp_controller, omp_role):
            self.assertTrue(callable(module.main))

        cfg.write_text(json.dumps({"provider": "openai"}))
        with self.assertRaisesRegex(session.Refused, "provider requires model"):
            session.load(cfg, "author")

        cfg.write_text(json.dumps({"author": {"tools": "bash,subagent"}}))
        with self.assertRaisesRegex(session.Refused, "author.tools"):
            session.load(cfg, "author")

        cfg.write_text(json.dumps({"effort": "turbo"}))
        with self.assertRaisesRegex(session.Refused, "effort"):
            session.load(cfg, "author")

    def test_command_flags_disable_discovery_mcp_lsp_and_extensions(self):
        cfg = self.root / "omp.json"
        cfg.write_text(json.dumps({"provider": "p1", "model": "m1", "effort": "medium"}))
        loaded = session.load(cfg, "author")
        cmd = session.command(loaded, "bash,read", {"omp": "/usr/local/bin/omp"})
        self.assertEqual(cmd[:4], ["/usr/local/bin/omp", "-p", "--mode", "json"])
        for flag in ("--no-session", "--no-extensions", "--no-skills", "--no-rules",
                     "--no-context-files", "--no-tools", "--auto-approve", "--offline"):
            self.assertIn(flag, cmd)
        # Pi-only flags that OMP rejects must not be passed.
        for flag in ("--no-mcp", "--no-prompt-templates", "--no-themes", "--no-approve"):
            self.assertNotIn(flag, cmd)
        self.assertIn("--provider", cmd)
        self.assertIn("--model", cmd)
        self.assertIn("--thinking", cmd)
        self.assertEqual(cmd[cmd.index("--tools") + 1], "bash,read")

    def test_read_settles_on_agent_end_without_will_retry_and_reads_details_exit_code(self):
        # Real OMP emits no agent_settled and omits willRetry on the final agent_end.
        log = self.root / "events.jsonl"
        events = [
            {"type": "tool_execution_start", "toolCallId": "b1", "toolName": "bash",
             "args": {"command": "exit 3"}},
            {"type": "tool_execution_end", "toolCallId": "b1", "toolName": "bash",
             "result": {"content": [{"type": "text", "text": "(no output)\n\n[exit code 3]"}],
                        "details": {"exitCode": 3}, "isError": True}, "isError": True},
            {"type": "tool_execution_start", "toolCallId": "r1", "toolName": "read",
             "args": {"path": ".nanolize-rewrite/reference/src/lib.rs"}},
            {"type": "tool_execution_end", "toolCallId": "r1", "toolName": "read",
             "result": {"content": [{"type": "text", "text": "ok"}]}, "isError": False},
            _assistant_event("done", inp=50, out=10, cache_read=20, cache_write=5, cost=0.02),
            {"type": "agent_end", "messages": []},
        ]
        log.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        parsed = session.read(log, lent=["src/lib.rs"])
        self.assertTrue(parsed["from_result"])
        self.assertTrue(session.finished(0, parsed["result"]))
        self.assertEqual(parsed["model"], "prov/gpt-test")
        self.assertEqual(parsed["counts"], {"input": 50, "output": 10, "cache_read": 20, "cache_creation": 5})
        self.assertEqual(parsed["opened"], {"src/lib.rs"})
        self.assertEqual(len(parsed["commands"]), 1)
        self.assertEqual(parsed["commands"][0]["exit_code"], 3)
        self.assertEqual(len(parsed["calls"]), 2)
        self.assertEqual(parsed["calls"][1], {"type": "nanolize.tool", "schema_version": 1, "tool": "read", "ok": True})

        # willRetry=True must not settle the session before the retry finishes.
        retry_log = self.root / "retry.jsonl"
        retry_log.write_text("\n".join(json.dumps(e) for e in [
            _assistant_event("", stop="error", error="overloaded", inp=0, out=0, cache_read=0, cache_write=0, cost=0),
            {"type": "agent_end", "willRetry": True},
        ]) + "\n")
        self.assertFalse(session.read(retry_log)["from_result"])

        # stopReason=error on the final agent_end is a failure even with exit=0.
        err_log = self.root / "err.jsonl"
        err_log.write_text("\n".join(json.dumps(e) for e in [
            _assistant_event("", stop="error", error="402 insufficient_balance", inp=0, out=0, cache_read=0, cache_write=0, cost=0),
            {"type": "agent_end"},
        ]) + "\n")
        err_parsed = session.read(err_log)
        self.assertFalse(session.finished(0, err_parsed["result"]))
        self.assertIn("402 insufficient_balance", err_parsed["said"])

    def test_aborted_agent_end_is_an_error_even_with_exit_zero(self):
        log = self.root / "aborted.jsonl"
        log.write_text("\n".join(json.dumps(e) for e in [
            _assistant_event("partial", stop="aborted"),
            {"type": "agent_end", "aborted": True},
        ]) + "\n")
        parsed = session.read(log)
        self.assertTrue(parsed["from_result"])
        self.assertFalse(session.finished(0, parsed["result"]))
        self.assertEqual(parsed["result"]["subtype"], "error")

    def test_stage_auth_uses_validated_cli_and_scrubs_private_env(self):
        fake_omp = self.root / "validated-omp"
        fake_omp.write_text(
            "#!/bin/sh\n"
            'if [ "$1 $2" = "auth export" ]; then echo "{}"; exit 0; fi\n'
            'if [ "$1 $2" = "auth import" ]; then\n'
            '  cat >/dev/null\n'
            '  [ -z "$NANOLIZE_PRIVATE_PATHS" ] && [ -z "$NANOLIZE_PRIVATE_PATHS_JSON" ] || exit 9\n'
            '  touch "$PI_CODING_AGENT_DIR/agent.db"\n'
            "fi\n")
        fake_omp.chmod(0o755)
        source_dir = self.root / "src-agent"
        source_dir.mkdir()
        (source_dir / "agent.db").write_bytes(b"cipher")
        with mock.patch.object(session, "config", return_value=source_dir), \
                mock.patch.object(session, "lodging", return_value=self.root / "lodge"), \
                mock.patch.dict(os.environ, {"NANOLIZE_PRIVATE_PATHS": "/secret",
                                             "NANOLIZE_PRIVATE_PATHS_JSON": '["/secret"]'}):
            session._stage_auth(cli=str(fake_omp))
        self.assertTrue((self.root / "lodge" / ".omp" / "agent" / "agent.db").is_file())

    def test_read_clears_transient_error_after_auto_retry_recovery(self):
        log = self.root / "recovered.jsonl"
        events = [
            _assistant_event("", stop="error", error="overloaded", inp=0, out=0, cache_read=0, cache_write=0, cost=0),
            {"type": "agent_end", "willRetry": True},
            {"type": "auto_retry_start", "attempt": 1, "maxAttempts": 3, "delayMs": 2000, "errorMessage": "overloaded"},
            _assistant_event('{"ok": true}', stop="stop", inp=120, out=15, cache_read=0, cache_write=0, cost=0.01),
            {"type": "auto_retry_end", "success": True, "attempt": 1},
            {"type": "agent_end", "willRetry": False},
        ]
        log.write_text("\n".join(json.dumps(e) for e in events) + "\n")
        parsed = session.read(log)
        self.assertTrue(parsed["from_result"])
        self.assertTrue(session.finished(0, parsed["result"]))
        self.assertEqual(parsed["result"]["subtype"], "success")
        self.assertFalse(parsed["result"]["is_error"])
        self.assertEqual(parsed["result"]["result"], '{"ok": true}')
        self.assertIsNone(parsed["said"])


class OmpAdapterIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix="nanolize-omp-e2e-")
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.bindir = _make_stub_bin(self.root)
        self.workspace = self.root / "work"
        self.workspace.mkdir()
        self.omp_dir = self.root / "owner-omp-agent"
        self.omp_dir.mkdir()
        (self.omp_dir / "config.yml").write_text("default_model: prov/gpt-test\n")
        (self.omp_dir / "models.yml").write_text("providers: {}\n")
        (self.omp_dir / "agent.db").write_bytes(b"sqlite-stub")
        (self.omp_dir / "sessions").mkdir()
        (self.omp_dir / "sessions" / "old.jsonl").write_text("secret-original\n")
        self.record_dir = self.root / "records"
        self.settings = self.root / "omp-runners.json"
        self.settings.write_text(json.dumps({
            "model": "prov/gpt-test",
            "effort": "low",
            "sandbox": "none",
            "record_dir": str(self.record_dir),
            "author": {"attempts": 1},
        }))
        self.env = {
            **os.environ,
            "PATH": str(self.bindir) + os.pathsep + os.environ.get("PATH", ""),
            "PI_CODING_AGENT_DIR": str(self.omp_dir),
        }

    def test_omp_author_emits_usage_and_opened_references(self):
        ref_dir = self.workspace / ".nanolize-rewrite"
        ref_dir.mkdir()
        (ref_dir / "reference.json").write_text(json.dumps({"files": ["src/lib.rs"]}))
        (self.bindir / "plan.json").write_text(json.dumps([{
            "exit": 0,
            "events": [
                {"type": "tool_execution_start", "toolCallId": "r1", "toolName": "read",
                 "args": {"path": ".nanolize-rewrite/reference/src/lib.rs"}},
                {"type": "tool_execution_end", "toolCallId": "r1", "toolName": "read",
                 "result": {"content": [{"type": "text", "text": "x"}]}, "isError": False},
                _assistant_event("implemented"),
                {"type": "agent_end"},
            ],
        }]))
        proc = _run_adapter("omp_author", ["--settings", str(self.settings)], cwd=self.workspace, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        by_type = {ev["type"]: ev for ev in events}
        self.assertEqual(by_type["nanolize.usage"]["usage"]["input_tokens"], 115)
        self.assertEqual(by_type["nanolize.reference"]["opened"], 1)

    def test_omp_controller_retries_malformed_and_saves_json_answer(self):
        schema_path = self.root / "schema.json"
        result_path = self.root / "result.json"
        schema_path.write_text(json.dumps({
            "type": "object", "required": ["calls"],
            "properties": {"calls": {"type": "array"}},
        }))
        (self.bindir / "plan.json").write_text(json.dumps([
            {"exit": 0, "events": [_assistant_event("not json"), {"type": "agent_end"}]},
            {"exit": 0, "events": [_assistant_event('{"calls": []}'), {"type": "agent_end"}]},
        ]))
        proc = _run_adapter("omp_controller", ["--settings", str(self.settings), str(result_path), str(schema_path)],
                            cwd=self.workspace, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(json.loads(result_path.read_text()), {"calls": []})

    def test_omp_role_writes_handoff_answer_and_emits_commands_and_usage(self):
        schema_path = self.root / "role-schema.json"
        result_path = self.root / "role-result.json"
        schema_path.write_text(json.dumps({"type": "object", "required": ["status"]}))
        (self.bindir / "plan.json").write_text(json.dumps([{
            "exit": 0,
            "answer": {"status": "ok"},
            "events": [
                {"type": "tool_execution_start", "toolCallId": "b1", "toolName": "bash",
                 "args": {"command": "echo check"}},
                {"type": "tool_execution_end", "toolCallId": "b1", "toolName": "bash",
                 "result": {"content": [{"type": "text", "text": "check"}],
                            "details": {"exitCode": 0}}, "isError": False},
                _assistant_event("wrote answer"),
                {"type": "agent_end"},
            ],
        }]))
        proc = _run_adapter("omp_role", ["--settings", str(self.settings), str(result_path), str(schema_path)],
                            cwd=self.workspace, env=self.env)
        self.assertEqual(proc.returncode, 0, proc.stderr + proc.stdout)
        self.assertEqual(json.loads(result_path.read_text()), {"status": "ok"})
        events = [json.loads(line) for line in proc.stdout.splitlines() if line.strip()]
        types = [ev["type"] for ev in events]
        self.assertIn("nanolize.command", types)
        self.assertIn("nanolize.usage", types)

    def test_stage_auth_copies_config_models_and_agent_db_only(self):
        stub_env = {"PI_CODING_AGENT_DIR": str(self.omp_dir),
                    "PATH": str(self.bindir) + os.pathsep + os.environ.get("PATH", "")}
        with mock.patch.dict(os.environ, stub_env):
            session._stage_auth()
            staged = session.lodging() / ".omp" / "agent"
            self.assertTrue((staged / "config.yml").is_file())
            self.assertTrue((staged / "models.yml").is_file())
            self.assertTrue((staged / "agent.db").is_file())
            self.assertEqual((staged / "agent.db").read_bytes(), b"imported-db")
            self.assertFalse((staged / "sessions").exists())
            self.assertEqual(stat.S_IMODE((staged / "agent.db").stat().st_mode), 0o600)

    def test_branch_pair_and_confinement_recognize_omp(self):
        jid = "a" * 32
        self.assertEqual(execution.job_branch([sys.executable, "-P", "-m", "nanolize.runners.omp_author",
                                               "--settings", str(self.settings)], jid),
                         "omp/nanolize-" + jid)
        sandboxed_cfg = self.root / "omp-bwrap.json"
        sandboxed_cfg.write_text(json.dumps({"sandbox": "bwrap"}))
        self.assertTrue(pair._adapter_isolates([sys.executable, "-P", "-m", "nanolize.runners.omp_author",
                                                "--settings", str(sandboxed_cfg)]))
        self.assertFalse(pair._adapter_isolates([sys.executable, "-P", "-m", "nanolize.runners.omp_author",
                                                 "--settings", str(self.settings)]))
        with mock.patch.dict(os.environ, {"PI_CODING_AGENT_DIR": str(self.omp_dir)}):
            self.assertEqual(confinement.omp_config(), self.omp_dir)
            self.assertIn(confinement.real(self.omp_dir), confinement.kept_back())


if __name__ == "__main__":
    unittest.main()
