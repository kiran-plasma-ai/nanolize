# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Real HTTP authorization and a detached Git/fake-runner workflow."""
import http.cookiejar
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch
from urllib.error import HTTPError
from urllib.request import Request, build_opener, HTTPCookieProcessor, urlopen

from nanolize import execution
from nanolize.execution import ExecutionController
from nanolize.execution_server import (ReviewServer, start_execution_review, execution_review_status, stop_execution_review,
                                  execution_job_status, cancel_execution_job)


class ReviewStartupPayloadTests(unittest.TestCase):
    def test_detached_review_server_strips_agent_harness_session_markers(self):
        from nanolize import confinement
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            repo = base / "repo"
            repo.mkdir()
            (repo / "core.py").write_text("def answer():\n    return 42\n")
            (repo / "test_core.py").write_text("from core import answer\nassert answer() == 42\n")
            for argv in (["init", "-q"], ["add", "."],
                         ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]):
                subprocess.run(["git", *argv], cwd=repo, check=True, capture_output=True)
            manifest = base / "manifest.json"
            manifest.write_text(json.dumps({
                "schema_version": 1, "name": "Tiny", "goal": "Keep answer",
                "capabilities": [{"id": "core", "label": "Core", "required": True, "paths": ["core.py"]}],
                "checks": [{"name": "answer", "argv": [sys.executable, "-B", "test_core.py"],
                            "capabilities": ["core"], "inputs": ["test_core.py"], "compare": "output"}],
            }))
            markers = {"OMP_BASH_SESSION": "sess@12345", "PI_SESSION_ID": "sess", "CLAUDECODE": "1"}
            real_popen = subprocess.Popen
            captured = {}

            def fake_popen(argv, *args, **kwargs):
                if isinstance(argv, list) and "nanolize.execution_server" in argv:
                    captured["env"] = kwargs.get("env")
                    directory = next((base / "state").rglob("control.json")).parent
                    payload = json.loads((directory / "control.json").read_text())
                    (directory / "receipt.json").write_text(json.dumps({
                        "review_id": payload.get("review_id") or directory.name,
                        "status": "ready", "url": "http://127.0.0.1:9/", "public": False,
                    }))
                    proc = Mock()
                    proc.pid = 424242
                    proc.stdin = io.BytesIO()
                    proc.poll.return_value = None
                    return proc
                return real_popen(argv, *args, **kwargs)

            with patch.dict(os.environ, markers), patch("subprocess.Popen", side_effect=fake_popen):
                start_execution_review(
                    repo, manifest, base / "state", runner_argv=[sys.executable, "-c", "pass"],
                    allow_execution=True, api_only=True, auth_token="private-test-token-" + "A" * 48,
                    unattended=True, strategy="fixed", check_validation={"design": False})
            env = captured["env"]
            for key in markers:
                self.assertNotIn(key, env)
            self.assertEqual(env["PATH"], os.environ["PATH"])
            self.assertEqual(confinement.detached_environment({"OMP_BASH_SESSION": "x@1", "PATH": "/bin"}),
                             {"PATH": "/bin"})

    def test_private_knowledge_config_larger_than_two_mib_is_not_truncated(self):
        from nanolize.execution_server import _worker_config
        config = {"manifest": {"knowledge": {"overview": "x" * (2 * 1024 * 1024)}},
                  "runner_argv": ["fixed-owner-runner"], "public_max_jobs": 1}
        stream = io.BytesIO(json.dumps(config).encode() + b"\n")
        self.assertEqual(_worker_config(stream), config)

    def test_oversized_private_config_is_rejected_with_a_bounded_read(self):
        from nanolize.execution_server import _worker_config
        stream = io.BytesIO(b" " * 1000)
        with patch("nanolize.execution_server.MAX_CONFIG_BYTES", 128):
            with self.assertRaisesRegex(ValueError, "startup configuration exceeds"):
                _worker_config(stream)
        self.assertEqual(stream.tell(), 129)


class ReviewHTTPTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        self.root = self.base / "repo"
        self.root.mkdir()
        (self.root / "core.py").write_text("def answer():\n    x=42\n    return x\n")
        (self.root / "extra.py").write_text("def optional():\n    return True\n" + "# optional\n" * 30)
        (self.root / "test_core.py").write_text("from core import answer\nassert answer()==42\n")
        for argv in [["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=self.root, check=True, capture_output=True)
        self.manifest = {"schema_version": 1, "name": "Tiny review", "goal": "Preserve answer", "capabilities": [
            {"id": "core", "label": "Core", "required": True, "paths": ["core.py"]},
            {"id": "extra", "label": "Extra", "paths": ["extra.py"]}], "checks": [
            {"name": "answer", "argv": [sys.executable, "-B", "test_core.py"], "capabilities": ["core"], "inputs": ["test_core.py"], "compare": "output"}]}
        self.manifest_path = self.base / "manifest.json"
        self.manifest_path.write_text(json.dumps(self.manifest))
        runner = self.base / "runner.py"
        runner.write_text("from pathlib import Path\nimport sys,time\nsys.stdin.read()\np=Path(sys.argv[1])\ntime.sleep(.2)\n(p/'extra.py').unlink(missing_ok=True)\n(p/'core.py').write_text('def answer():\\n    return 42\\n')\n")
        self.argv = [sys.executable, str(runner), "{worktree}"]
        self.state = self.base / "state"
        self.controller = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                              allow_execution=True, strategy="fixed")
        self.selection = {"schema_version": 3, "manifest_sha256": self.controller.plan["manifest_sha256"], "retain_percent": 50, "locked": [], "excluded": ["extra"]}
        self.selection["operation_contract_digest"] = self.controller.operation_contract_digest
        self.secret = "private-test-token-" + "A" * 48

    def serve(self, api_only=True):
        server = ReviewServer(self.controller, api_only=api_only, auth_token=self.secret, document=b"<html>Review</html>")
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def request(self, url, *, body=None, headers=None, opener=None):
        request = Request(url, data=None if body is None else body.encode(), headers=headers or {})
        try:
            response = (opener.open if opener else urlopen)(request, timeout=10)
        except HTTPError as error:
            response = error
        with response:
            raw = response.read()
            return response.status, raw, response.headers

    def job(self, job_id, profile=None, created=None):
        """A finished job saved in the shared state root, owned by this controller unless told otherwise."""
        directory = self.state / "jobs" / "jobs" / job_id
        directory.mkdir(parents=True)
        (directory / "config.json").write_text(json.dumps({"job_id": job_id, "job_dir": str(directory),
            "owner_profile": profile or self.controller._profile, "created_epoch": created or time.time()}))
        (directory / "public.json").write_text(json.dumps({"job_id": job_id, "status": "succeeded"}))

    def auth(self, **extra):
        return {"Authorization": "Bearer " + self.secret, "Content-Type": "application/json", "Idempotency-Key": "request-1234567890", **extra}

    def test_api_only_has_no_anonymous_bootstrap_or_token_in_health(self):
        server = self.serve()
        self.assertEqual(self.request(server.url + "/")[0], 404)
        self.assertEqual(self.request(server.url + "/api/health")[0], 401)
        status, body, headers = self.request(server.url + "/api/health", headers=self.auth())
        self.assertEqual(status, 200)
        self.assertEqual(json.loads(body), {"ready": True, "operation_contract_digest": self.controller.operation_contract_digest})
        self.assertNotIn(self.secret.encode(), body)
        self.assertNotIn("Set-Cookie", headers)
        self.assertEqual(self.request(server.url + "/_control/status", headers=self.auth())[0], 401)

    def test_local_cookie_rejects_cross_origin_forwarded_and_rebinding(self):
        server = self.serve(api_only=False)
        opener = build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
        self.assertEqual(self.request(server.page_url, opener=opener)[0], 200)
        headers = {"Content-Type": "application/json", "Idempotency-Key": "request-1234567890"}
        selection = json.dumps(self.selection)
        self.assertEqual(self.request(server.url + "/api/jobs", body=selection, headers=headers, opener=opener)[0], 401)
        self.assertEqual(self.request(server.url + "/api/jobs", body=selection, headers={**headers,"Origin":"https://evil.example"}, opener=opener)[0], 401)
        self.assertEqual(self.request(server.page_url, headers={"Host":"evil.example"})[0], 403)
        self.assertEqual(self.request(server.page_url, headers={"X-Forwarded-For":"203.0.113.1"})[0], 403)
        self.assertFalse((self.state / "jobs").exists())

    def test_the_page_and_its_cookie_are_for_who_holds_the_pages_key(self):
        # Safety recheck (F5, F15): GET / gave the page's cookie to whoever asked, and every process
        # on the machine reaches a loopback port. With the cookie and an Origin header, which a
        # script writes as well as a browser, Submit started the owner's job and the chat's agent
        # read the original for it.
        server = self.serve(api_only=False)
        headers = {"Content-Type": "application/json", "Idempotency-Key": "request-1234567890", "Origin": server.url}
        selection = json.dumps(self.selection)
        with patch.object(self.controller, "submit", side_effect=AssertionError("nothing may be submitted")):
            for path in ("/", "/?key=", "/?key=" + server.page_key[:-1] + "x", "/?key=" + server.page_key + "x",
                         "/?other=" + server.page_key, "/?key=" + server.page_key + "&key=" + server.page_key,
                         "/?" + server.page_key, "/?key=" + server.cookie_token):
                with self.subTest(path=path):
                    stranger = build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
                    status, body, answer = self.request(server.url + path, opener=stranger)
                    self.assertEqual(status, 403)
                    self.assertNotIn("Set-Cookie", answer)
                    self.assertIn(b"the link nanolize gave", body)
                    self.assertNotIn(b"Review", body)
                    # What it then sends is a request without the cookie: Host and Origin are not enough.
                    self.assertEqual(self.request(server.url + "/api/jobs", body=selection, headers=headers,
                                                  opener=stranger)[0], 401)
                    self.assertEqual(self.request(server.url + "/api/chat", body="{}", headers=headers,
                                                  opener=stranger)[0], 401)
                    self.assertEqual(self.request(server.url + "/api/health", opener=stranger)[0], 401)
        self.assertFalse((self.state / "jobs").exists())
        # Who opens the link is given the page and its cookie, and the cookie serves a reload
        # without the key (the page takes the key out of its address).
        opener = build_opener(HTTPCookieProcessor(http.cookiejar.CookieJar()))
        status, body, answer = self.request(server.page_url, opener=opener)
        self.assertEqual((status, body), (200, b"<html>Review</html>"))
        self.assertIn("HttpOnly; SameSite=Strict", answer["Set-Cookie"])
        self.assertEqual(self.request(server.url + "/", opener=opener)[0], 200)
        self.assertEqual(self.request(server.url + "/api/health", opener=opener)[0], 200)
        self.assertEqual(self.request(server.url + "/?key=wrong", opener=opener)[0], 200)
        # The key opens the page and nothing else: it is no credential of the API or the control channel.
        for credential in ({"Authorization": "Bearer " + server.page_key}, {"Cookie": server.cookie_name + "=" + server.page_key}):
            self.assertEqual(self.request(server.url + "/api/health", headers=credential)[0], 401)
            self.assertEqual(self.request(server.url + "/_control/status", headers=credential)[0], 401)
        self.assertEqual(self.request(server.url + "/api/health?key=" + server.page_key)[0], 401)
        # An API-only service has no page, with or without a key.
        self.assertEqual(self.request(self.serve().url + "/?key=" + server.page_key)[0], 404)

    def test_json_and_route_boundaries_never_start_a_job(self):
        server = self.serve()
        url = server.url + "/api/jobs"
        for body in ['{"schema_version":1,"schema_version":1}', '{"retain_percent":NaN}', '[]', '{}']:
            self.assertEqual(self.request(url, body=body, headers=self.auth())[0], 400)
        # A selection holds the fields of its schema and no other: one that names a task assessment is none.
        switched = json.dumps({**self.selection, "task_effort_enabled": False})
        self.assertEqual(self.request(url, body=switched, headers=self.auth())[0], 400)
        self.assertEqual(self.request(url, body="x" * (64*1024+1), headers=self.auth())[0], 413)
        self.assertEqual(self.request(url, body="{}", headers=self.auth(**{"Content-Type":"text/plain"}))[0], 415)
        self.assertEqual(self.request(url + "?path=/tmp/anything", body="{}", headers=self.auth())[0], 404)
        self.assertEqual(self.request(url + "/" + "0" * 32, headers=self.auth())[0], 404)
        self.assertFalse((self.state / "jobs").exists())

    def test_http_submit_actual_worktree_pipeline_idempotency_and_source_binding(self):
        server = self.serve()
        payload = json.dumps(self.selection)
        code, raw, _ = self.request(server.url + "/api/jobs", body=payload, headers=self.auth())
        self.assertEqual(code, 202, raw)
        job = json.loads(raw)
        duplicate = json.loads(self.request(server.url + "/api/jobs", body=payload, headers=self.auth())[1])
        self.assertEqual(duplicate["job_id"], job["job_id"])
        changed = {**self.selection, "retain_percent": 100}
        self.assertEqual(self.request(server.url + "/api/jobs", body=json.dumps(changed), headers=self.auth())[0], 409)
        deadline = time.monotonic() + 20
        while job["status"] in {"queued","running"} and time.monotonic() < deadline:
            time.sleep(.1)
            job = json.loads(self.request(server.url + job["status_url"], headers=self.auth())[1])
        self.assertEqual(job["status"], "completed_with_gaps", job)
        self.assertNotIn(str(self.root), json.dumps(job))
        self.assertEqual((self.root / "core.py").read_text(), "def answer():\n    x=42\n    return x\n")
        self.assertTrue((self.root / "extra.py").is_file())
        (self.root / "core.py").write_text("def answer(): return 0\n")
        self.assertEqual(self.request(server.url + "/api/jobs", body=payload, headers=self.auth(**{"Idempotency-Key":"new-key-1234567890"}))[0], 409)

    def test_refused_job_actions_explain_themselves_without_private_detail(self):
        # Before: every refusal read "Invalid selection; reload the current review".
        from nanolize import execution
        server = self.serve()
        body = json.dumps({"operation_contract_digest": self.controller.operation_contract_digest})
        url = server.url + "/api/jobs/" + "a" * 32 + "/resume"
        self.job("a" * 32)
        cases = ((execution.ResumeUnavailable("private: attempt limit"), 409, "outcome is final"),
                 # A job interrupted in its freeze is told so, and not only that its outcome is final.
                 (execution.FreezeInterrupted("private: which step"), 409, "An interrupted freeze cannot be resumed"),
                 (execution.CheckpointInvalid("private /state/jobs path changed"), 409, "Resume refused"),
                 (execution.RuntimeIncompatible("private digest"), 409, "Resume refused"),
                 (execution.JobBudgetExceeded("private budget"), 409, "budget is exhausted"),
                 (execution.SourceVersionChanged("private source"), 409, "source checkout changed"),
                 (execution.RuntimeMismatch("private digests"), 409, "another nanolize version"),
                 (FileNotFoundError("/private/config.json"), 404, "Job not found"))
        for error, code, text in cases:
            with self.subTest(error=type(error).__name__), \
                    patch.object(self.controller, "resume", side_effect=error):
                status, raw, _ = self.request(url, body=body, headers=self.auth())
                self.assertEqual(status, code, raw)
                self.assertIn(text, json.loads(raw)["error"])
                self.assertNotIn(b"private", raw)

    def test_a_public_visitor_is_not_told_the_names_of_the_owners_machines(self):
        # Review A-14. A job whose worker runs on another machine than the one that reads its status says
        # where (executor.worker: the worker's host, and the reader's in its sentence). The gateway of a
        # public review forwards the job whole, so every visitor's poll carried both names.
        from nanolize.public_review import VISITOR
        server = self.serve()
        self.job("a" * 32)
        worker = {"host": "node-17", "heartbeat_age_seconds": 3.0,
                  "message": "The job's worker is not a process of this machine (login-1): its lease names node-17"}
        record = {"job_id": "a" * 32, "status": "running", "executor": {"kind": "local", "state": "running", "worker": worker}}
        url = server.url + "/api/jobs/" + "a" * 32
        body = json.dumps({"operation_contract_digest": self.controller.operation_contract_digest})
        with patch.object(self.controller, "status", return_value=record), \
                patch.object(self.controller, "cancel", return_value=record):
            status, raw, _ = self.request(url, headers=self.auth())  # the owner's own client
            self.assertEqual((status, json.loads(raw)["executor"]["worker"]), (200, worker))
            for visit in (dict(), dict(body=body)):
                status, raw, _ = self.request(url + ("/cancel" if visit else ""), headers={**self.auth(), VISITOR: "1"}, **visit)
                self.assertIn(status, (200, 202), raw)
                self.assertEqual(json.loads(raw)["executor"], {"kind": "local", "state": "running"})
                for name in (b"node-17", b"login-1"):
                    self.assertNotIn(name, raw)
        self.assertEqual(record["executor"]["worker"], worker)  # the controller's own answer is not changed

    def test_readiness_refusal_names_codes_and_capabilities_without_paths(self):
        # Before: a 400 "Invalid selection; reload the current review", whatever was missing.
        from nanolize.execution_readiness import ReadinessBlocked
        server = self.serve()
        refusal = ReadinessBlocked([{"code": "selected_leaf_checks_missing", "capabilities": ["core"]},
                                    {"code": "rewrite_source_mapping_incomplete", "paths": ["/private/x.py"]}])
        with patch.object(self.controller, "submit", side_effect=refusal):
            status, raw, _ = self.request(server.url + "/api/jobs", body=json.dumps(self.selection), headers=self.auth())
        self.assertEqual(status, 422, raw)
        self.assertEqual(json.loads(raw)["error"], "This selection cannot start: rewrite_source_mapping_incomplete; "
                         "selected_leaf_checks_missing (core). Deselect the listed capabilities or ask the owner to add direct checks.")

    def test_a_certain_failure_is_named_to_a_browser_by_its_code_and_to_nobody_by_its_paths(self):
        from nanolize.execution_readiness import ReadinessBlocked
        server = self.serve()
        refusal = ReadinessBlocked([{"code": "check_freezes_production_source", "check": "private-check",
                                    "paths": ["private/run.sh"], "detail": "Check private-check ... private/run.sh"}])
        with patch.object(self.controller, "submit", side_effect=refusal):
            status, raw, _ = self.request(server.url + "/api/jobs", body=json.dumps(self.selection), headers=self.auth())
        self.assertEqual(status, 422, raw)
        self.assertEqual(json.loads(raw), {"error": "This selection cannot start: check_freezes_production_source. The "
                                           "owner has to correct the checks that the readiness audit names "
                                           "(check_freezes_production_source): a job with them fails for certain."})
        self.assertNotIn(b"private", raw)
        # Beside a gap that a selection can avoid, both are said.
        refusal = ReadinessBlocked([{"code": "selected_leaf_checks_missing", "capabilities": ["core"]},
                                    {"code": "check_inputs_unavailable_in_commit", "check": "private-check",
                                     "paths": ["private/link"], "detail": "private"}])
        with patch.object(self.controller, "submit", side_effect=refusal):
            status, raw, _ = self.request(server.url + "/api/jobs", body=json.dumps(self.selection), headers=self.auth())
        self.assertEqual(json.loads(raw)["error"], "This selection cannot start: check_inputs_unavailable_in_commit; "
                         "selected_leaf_checks_missing (core). Deselect the listed capabilities or ask the owner to add "
                         "direct checks. The owner has to correct the checks that the readiness audit names "
                         "(check_inputs_unavailable_in_commit): a job with them fails for certain.")
        # An input that only the checkout lacks is a gap like the others (a fixed job's; a controller job goes on).
        refusal = ReadinessBlocked([{"code": "check_inputs_unavailable", "check": "private-check", "detail": "private"}])
        with patch.object(self.controller, "submit", side_effect=refusal):
            status, raw, _ = self.request(server.url + "/api/jobs", body=json.dumps(self.selection), headers=self.auth())
        self.assertEqual(json.loads(raw), {"error": "This selection cannot start: check_inputs_unavailable. Deselect "
                                           "the listed capabilities or ask the owner to add direct checks."})
        self.assertNotIn(b"private", raw)

    def test_an_interpreter_no_compute_node_may_see_is_told_before_the_submit(self):
        # The receipt of the start names the interpreter of the checks and what it resolves to, where the
        # review's checks go to a node; it is told like the audit's notes, and the review starts all the same.
        from nanolize import check_executor
        with patch.object(check_executor, "filesystem", return_value="overlay"), \
                patch.object(check_executor, "detect", return_value={"kind": "slurm", "reason": "configured"}):
            receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        self.assertEqual(len(receipt["check_notes"]), 1)  # before: no such key
        self.assertRegex(receipt["check_notes"][0], r"^The interpreter of 1 check of this review \(answer\), "
                         + re.escape(sys.executable) + ".* is on this machine's own disk")
        self.assertIn(os.path.realpath(sys.executable), receipt["check_notes"][0])
        with urlopen(receipt["url"], timeout=10) as response:
            self.assertNotIn("names files that other tools run or obey", response.read().decode())
        # Where the checks stay on this machine nothing is said.
        with patch.object(check_executor, "filesystem", return_value="overlay"), \
                patch.object(check_executor, "detect", return_value={"kind": "local", "reason": "configured"}):
            quiet = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.addCleanup(stop_execution_review, self.state, quiet["review_id"])
        self.assertNotIn("check_notes", quiet)

    def test_what_the_snapshot_of_the_original_only_noted_is_in_the_receipt_and_counted_on_the_page(self):
        # issue #64: a file that is no production source and does not parse, and a link to a directory without
        # production source, no longer refuse a review. They are not passed over in silence: the receipt names
        # the files to the owner, and the page, which names no file, says that there are such notes.
        (self.root / "tests" / "data").mkdir(parents=True)
        (self.root / "tests" / "data" / "python2.py").write_text("print 'old'\n")
        (self.root / "assets").mkdir()
        (self.root / "assets" / "logo.svg").write_text("<svg/>\n")
        (self.root / "docs").mkdir()
        os.symlink("../assets", self.root / "docs" / "readme_assets")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.test",
                        "commit", "-qm", "Data and a link"], cwd=self.root, check=True, capture_output=True)
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
            allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        self.assertEqual(receipt["inventory_notes"], [
            "Noted when the original was read, and no reason against it: 1 link to a directory without production "
            "source is kept as a link (docs/readme_assets).",
            "Noted when the original was read, and no reason against it: 1 Python file that is no production source "
            "does not parse (tests/data/python2.py)."])
        kept = json.loads((self.state / "reviews" / receipt["review_id"] / "receipt.json").read_text())
        self.assertNotIn("inventory_notes", kept)  # beside the receipt, like the notes of the checks
        with urlopen(receipt["url"], timeout=10) as response:
            page = response.read().decode()
        self.assertIn("Reading the original gave 2 kinds of note that the review was not refused for", page)
        self.assertIn("The receipt of this review names the files to its owner (inventory_notes).", page)
        self.assertNotIn("Noted when the original was read", page)  # the lines that name the files

    def test_a_review_of_an_original_without_notes_says_nothing_of_them(self):
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
            allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        self.assertNotIn("inventory_notes", receipt)
        with urlopen(receipt["url"], timeout=10) as response:
            self.assertNotIn("kind of note", response.read().decode())

    def test_a_submit_that_keeps_a_file_which_does_not_parse_is_told_what_to_leave_out(self):
        # Review A-5: the review starts, because the selection it opens with leaves the capability out whose
        # file does not parse. On the page that capability is added and Submit pressed. Before: "Invalid
        # selection; reload the current review and use its exported scope" (400), which names nothing and
        # which a reload does not change. Now the page says how many files and which capability, and the
        # owner's channel names the file.
        from nanolize.execution_server import _code_digest
        (self.root / "stubs").mkdir()
        (self.root / "stubs" / "blocker.py").write_text("def broken(\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.test",
                        "commit", "-qm", "A stub that does not parse"], cwd=self.root, check=True, capture_output=True)
        self.manifest["capabilities"].append({"id": "stubs", "label": "Stubs", "paths": ["stubs"]})
        controller = ExecutionController(self.root, self.manifest, self.state / "jobs", runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed")
        self.assertEqual(controller.plan["selection"]["removed"], ["extra", "stubs"])
        code = "ABCD-EFGH-JKLM"
        server = ReviewServer(controller, auth_token=self.secret, document=b"<html>Review</html>",
                              submit={"salt": "5a" * 16, "sha256": _code_digest("5a" * 16, code)})
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        keeps = {"schema_version": 3, "manifest_sha256": controller.plan["manifest_sha256"], "retain_percent": 50,
                 "locked": [], "excluded": ["extra"], "operation_contract_digest": controller.operation_contract_digest}
        status, body, _ = self.request(server.url + "/api/jobs", body=json.dumps(keeps), headers=self.auth())
        self.assertEqual((status, json.loads(body)), (422, {"code": "selection_unreadable", "error": (
            "This selection cannot start a job: it uses 1 file of the original that nanolize could not read or "
            "parse. 1 file belongs to capabilities the selection keeps: leave those out (stubs).")}))
        status, body, _ = self.request(server.url + "/_control/submit", body=json.dumps(
            {"submit_code": code, "locked": ["stubs"]}), headers={
                "Authorization": "Bearer " + server.control_token, "Content-Type": "application/json"})
        answer = json.loads(body)
        self.assertEqual((status, answer.get("code")), (422, "selection_unreadable"), answer)
        self.assertEqual(answer["error"], json.loads(self.request(
            server.url + "/api/jobs", body=json.dumps(keeps), headers=self.auth())[1])["error"])
        self.assertEqual(answer["detail"], (
            "The selection uses files of the original that nanolize could not read or parse: Python analysis "
            "unavailable for stubs/blocker.py: SyntaxError (a file of what the selection keeps: leave out stubs). "
            "Repair them in the original and commit, or do what is said of each"
            + execution.PARSED_BY % sys.version_info[:2]))
        self.assertFalse((self.state / "jobs" / "jobs").exists())  # no job was made
        # The selection the review opened with is taken as before (no worker is launched for it here).
        with patch.object(ExecutionController, "_start", return_value=None):
            status, body, _ = self.request(server.url + "/api/jobs", body=json.dumps(
                {**keeps, "excluded": ["extra", "stubs"]}), headers=self.auth(**{"Idempotency-Key": "request-0987654321"}))
        self.assertEqual((status, json.loads(body).get("status")), (202, "queued"), body)

    def test_the_start_waits_for_its_service_as_long_as_planning_the_repository_takes(self):
        # The service plans the repository once more before it answers. A repository of a million lines takes
        # 85 seconds to plan, the start waited 30 and ended with "Review service startup timed out": the tool
        # could not start a review of it at all. The wait is what it was, and five times what the planning
        # took in this process where that is more.
        from nanolize import execution_server
        self.assertEqual([execution_server._startup_seconds(planned, public)
                          for planned, public in ((0.4, False), (0.4, True), (85, False), (85, True))], [30, 120, 425, 425])
        real, made, children = subprocess.Popen, execution_server.ExecutionController, []

        def service(program):
            """subprocess.Popen, with the review's service replaced by ``program`` (the others as they are)."""
            def started(argv, *args, **options):
                served = list(argv[-2:]) == ["nanolize.execution_server", "--worker"]
                child = real([sys.executable, "-c", program] if served else argv, *args, **options)
                if served:
                    children.append(child)
                return child
            return started

        def slow(*args, **options):
            time.sleep(6)
            return made(*args, **options)
        # Stand-ins: one second for the wait that was 30, a service that takes three seconds longer than it
        # would, and six seconds of planning in this process. The start is served.
        late = ("import runpy, sys, time; time.sleep(3); sys.argv = ['nanolize.execution_server', '--worker']; "
                "runpy.run_module('nanolize.execution_server', run_name='__main__')")
        with patch.object(execution_server, "STARTUP_SECONDS", 1), patch.object(subprocess, "Popen", service(late)), \
                patch.object(execution_server, "ExecutionController", slow):
            receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                             allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        self.assertEqual(execution_review_status(self.state, receipt["review_id"])["status"], "ready")
        # A start that hangs still ends, with the error it always had, and its process is ended.
        hung = "import sys, time; sys.stdin.read(); time.sleep(600)"
        del children[:]
        began = time.monotonic()
        with patch.object(execution_server, "STARTUP_SECONDS", 1), patch.object(subprocess, "Popen", service(hung)):
            with self.assertRaisesRegex(OSError, "^Review service startup timed out$"):
                start_execution_review(self.root, self.manifest_path, self.base / "state-hung", runner_argv=self.argv,
                                       allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.assertLess(time.monotonic() - began, 60)
        self.assertEqual(len(children), 1)
        self.assertIsNotNone(children[0].poll())

    def test_a_review_of_a_selection_no_test_can_be_designed_for_starts_and_is_told_so(self):
        # A project of Go alone, whose module file is not at its top: no selected capability holds source of an
        # ecosystem a job designs tests for, and the job has no build shell for its Go source either. The
        # readiness audit has two notes of the selection for it, which name no check. The start of the review
        # counted its notes by their checks and ended with a KeyError: no review of a Go, Rust or C project
        # could start. Now the receipt has the notes' words and the page a line of its own for each.
        # (With a go.mod at its top the same project is one a job designs Go tests for, and has neither note:
        # tests/test_compiled_design.py holds the notes of such a selection.)
        root = self.base / "gorepo"
        root.mkdir()
        (root / "calc.go").write_text("package calc\n\nfunc Add(a, b int) int {\n\treturn a + b\n}\n")
        (root / "calc_test.go").write_text(
            'package calc\n\nimport "testing"\n\nfunc TestAdd(t *testing.T) {\n\tif Add(1, 2) != 3 {\n\t\tt.Fatal("sum")\n\t}\n}\n')
        for argv in [["init", "-q"], ["add", "."], ["-c", "user.name=Fixture", "-c", "user.email=test@example.test", "commit", "-qm", "Original"]]:
            subprocess.run(["git", *argv], cwd=root, check=True, capture_output=True)
        manifest_path = self.base / "go-manifest.json"
        manifest_path.write_text(json.dumps({
            "schema_version": 1, "name": "Tiny Go review", "goal": "Preserve Add", "capabilities": [
                {"id": "core", "label": "Core", "required": True, "paths": ["calc.go"]}],
            "checks": [{"name": "reads", "capabilities": ["core"], "inputs": ["calc_test.go"], "compare": "output",
                        "argv": [sys.executable, "-B", "-c", "print(open('calc.go').read())"]}]}))
        receipt = start_execution_review(root, manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        self.assertEqual(len(receipt["check_notes"]), 2)
        self.assertRegex(receipt["check_notes"][0], r"^No test is designed for this selection in the language of its "
                                                    r"source, whatever the leaf test policy says: none of its 1 "
                                                    r"capabilities with source \(core\)")
        self.assertRegex(receipt["check_notes"][1], r"^No test file and no benchmark of their own language is designed for "
                                                    r"the selection's 1 capability of Go source \(core\).*build_shells\.go")
        with urlopen(receipt["url"], timeout=10) as response:
            page = response.read().decode()
        self.assertIn("No test is designed for the selection this review opens with", page)
        self.assertIn("the job has no build shell for: no test file and no benchmark of their own language is designed", page)
        self.assertNotIn("of the default selection name", page)  # no check is counted for a note that names none

    def test_a_check_that_names_a_tool_file_is_told_before_the_submit_and_its_job_starts(self):
        # The check prunes the directory: it passes on every candidate. Its job was refused at Submit as one
        # that fails for certain. Now the owner is told (the receipt names the check and the file, the page
        # says how many there are and names nothing) and the Submit is taken.
        from nanolize.execution_server import submit_execution_review
        (self.root / ".github/workflows").mkdir(parents=True)
        (self.root / ".github/workflows/ci.yml").write_text("on: push\n")
        subprocess.run(["git", "add", "."], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.test",
                        "commit", "-qm", "A workflow"], cwd=self.root, check=True, capture_output=True)
        self.manifest["checks"].append({"name": "walk", "capabilities": ["core"], "compare": "output", "argv": [
            "find", ".", "-path", "./.github", "-prune", "-o", "-name", "core.py", "-print"]})
        self.manifest_path.write_text(json.dumps(self.manifest))
        from nanolize import execution_readiness, verification
        with patch.object(execution_readiness, "audit_execution_readiness",
                          wraps=execution_readiness.audit_execution_readiness) as audited, \
                patch.object(verification, "_input_fingerprint", wraps=verification._input_fingerprint) as read:
            receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                allow_execution=True, strategy="fixed", public=False, unattended=True)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        # A review that is not public made no audit when it started, and the note costs it none: it is read
        # from the commands' words, so no input of a check is fingerprinted for it.
        self.assertEqual((audited.call_count, read.call_count), (0, 0))
        self.assertEqual(len(receipt["check_notes"]), 1)
        self.assertRegex(receipt["check_notes"][0], r"^Check walk names files that other tools run or obey "
                                                    r"\(\.github/workflows/ci\.yml\)\. If the check reads one, it fails")
        kept = json.loads((self.state / "reviews" / receipt["review_id"] / "receipt.json").read_text())
        self.assertNotIn("check_notes", kept)  # beside the receipt, like the notice of the manifest's contract
        with urlopen(receipt["url"], timeout=10) as response:
            page = response.read().decode()
        self.assertIn("1 check of the default selection names files that other tools run or obey", page)
        self.assertNotIn("Check walk names", page)
        job = submit_execution_review(self.state, receipt["review_id"], allow_execution=True,
                                      submit_code=receipt["submit_code"])
        self.assertIn(job["status"], {"queued", "running"}, job)
        audit = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "execution-readiness.json").read_text())
        self.assertEqual((audit["status"], [note["check"] for note in audit["notes"]]), ("ready", ["walk"]))
        deadline = time.monotonic() + 60
        while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(.1)
            job = execution_job_status(self.state, receipt["review_id"], job["job_id"])

    def test_a_refused_runner_argv_is_named_at_submit_without_paths(self):
        # Before: a 400 "Invalid selection; reload the current review".
        from nanolize.execution import RunnerArgvRefused
        server = self.serve()
        with patch.object(self.controller, "submit", side_effect=RunnerArgvRefused("not found: /private/codex")):
            status, raw, _ = self.request(server.url + "/api/jobs", body=json.dumps(self.selection), headers=self.auth())
        self.assertEqual(status, 409, raw)
        self.assertIn("name no executable", json.loads(raw)["error"])
        self.assertNotIn(b"private", raw)

    def test_the_owner_answers_a_question_over_the_review_and_a_visitor_does_not(self):
        """Before, the page that showed the controller's question named a command for the answer: answering took a
        terminal on the machine of the job, though the page already cancels and resumes the job."""
        from nanolize.public_review import VISITOR
        server = self.serve()
        self.job("a" * 32)
        url = server.url + "/api/jobs/" + "a" * 32 + "/answer"
        digest = self.controller.operation_contract_digest
        asked = {"operation_contract_digest": digest, "request_id": "clarification-1", "answer": "Yes: zero is a value."}
        with patch.object(self.controller, "answer", return_value={"job_id": "a" * 32, "status": "paused"}) as answer:
            status, raw, _ = self.request(url, body=json.dumps(asked), headers=self.auth())
            self.assertEqual((status, json.loads(raw)["status"]), (200, "paused"), raw)
            answer.assert_called_once_with("a" * 32, "clarification-1", "Yes: zero is a value.")
            # A visitor of a public review answers nothing for the owner, and the answer needs the review's authorization.
            status, raw, _ = self.request(url, body=json.dumps(asked), headers={**self.auth(), VISITOR: "1"})
            self.assertEqual((status, answer.call_count), (403, 1), raw)
            self.assertEqual(self.request(url, body=json.dumps(asked), headers={"Content-Type": "application/json"})[0], 401)
            # Nothing but the question's id and the answer goes with it, and the contract identity is checked as for every control.
            self.assertEqual(self.request(url, body=json.dumps({**asked, "extra": 1}), headers=self.auth())[0], 400)
            self.assertEqual(self.request(url, body=json.dumps({**asked, "operation_contract_digest": "0" * 64}), headers=self.auth())[0], 409)
            self.assertEqual(answer.call_count, 1)
        # What the tool refuses is said in its own bounded words; another review's job is not found.
        with patch.object(self.controller, "answer", side_effect=ValueError("clarification-1 already has a different answer")):
            status, raw, _ = self.request(url, body=json.dumps(asked), headers=self.auth())
        self.assertEqual((status, json.loads(raw)["error"]), (409, "clarification-1 already has a different answer"))
        self.job("b" * 32, profile="earlier-review-owner")
        other = server.url + "/api/jobs/" + "b" * 32 + "/answer"
        self.assertEqual(self.request(other, body=json.dumps(asked), headers=self.auth())[0], 404)
        # The other controls take the contract identity alone, as before: an answer's fields are no part of them.
        cancel = server.url + "/api/jobs/" + "a" * 32 + "/cancel"
        self.assertEqual(self.request(cancel, body=json.dumps(asked), headers=self.auth())[0], 400)

    def test_job_routes_serve_only_this_reviews_jobs(self):
        # Before: any job in the shared state root was readable here, and its control refused with 409, not 404.
        server = self.serve()
        self.job("b" * 32, profile="earlier-review-owner")
        self.job("c" * 32)
        body = json.dumps({"operation_contract_digest": self.controller.operation_contract_digest})
        self.assertEqual(self.request(server.url + "/api/jobs/" + "b" * 32, headers=self.auth())[0], 404)
        self.assertEqual(self.request(server.url + "/api/jobs/" + "b" * 32 + "/cancel", body=body, headers=self.auth())[0], 404)
        status, raw, _ = self.request(server.url + "/api/jobs/" + "c" * 32, headers=self.auth())
        self.assertEqual((status, json.loads(raw)["status"]), (200, "succeeded"))

    def test_review_service_counts_only_its_own_jobs(self):
        # Before: an earlier review's finished job in the same state root stopped a new review within 5 s,
        # and filled a public review's job quota.
        from nanolize.execution_server import _jobs_done
        started = time.time()
        self.job("b" * 32, profile="earlier-review-owner")
        self.job("c" * 32, created=started - 60)
        for config in ({"public": False, "public_max_jobs": 1}, {"public": True, "public_max_jobs": 1}):
            self.assertFalse(_jobs_done(self.controller, config, started))
        self.job("d" * 32)
        self.assertTrue(_jobs_done(self.controller, {"public": False, "public_max_jobs": 1}, started))
        self.assertTrue(_jobs_done(self.controller, {"public": True, "public_max_jobs": 1}, started))
        self.assertFalse(_jobs_done(self.controller, {"public": True, "public_max_jobs": 2}, started))

    def test_missing_or_old_operation_contract_never_creates_a_job(self):
        server = self.serve()
        old = {k:v for k,v in self.selection.items() if k != "operation_contract_digest"}
        for payload in [old, {**old, "operation_contract_digest": "0" * 64}]:
            code, raw, _ = self.request(server.url + "/api/jobs", body=json.dumps(payload), headers=self.auth())
            self.assertEqual(code, 409)
            self.assertEqual(json.loads(raw)["code"], "operation_contract_mismatch")
        self.assertFalse((self.state / "jobs").exists())

    def test_detached_service_preserves_behavior_policy_and_installation_failure_gate(self):
        (self.root / "test_core.py").write_text("from core import answer\nassert answer()==42\nprint(answer())\n")
        subprocess.run(["git", "add", "test_core.py"], cwd=self.root, check=True, capture_output=True)
        subprocess.run(["git", "-c", "user.name=Fixture", "-c", "user.email=test@example.test",
                        "commit", "-qm", "Freeze observable output"], cwd=self.root, check=True, capture_output=True)
        self.manifest["checks"][0]["compare"] = "output"
        self.manifest_path.write_text(json.dumps(self.manifest))
        configured = ExecutionController(self.root, self.manifest, self.state / "jobs",
            runner_argv=self.argv, allow_execution=True, strategy="fixed")
        selection = {**self.selection, "manifest_sha256": configured.plan["manifest_sha256"],
                     "operation_contract_digest": configured.operation_contract_digest}
        receipt = start_execution_review(self.root, self.manifest_path, self.state,
            runner_argv=self.argv, allow_execution=True, strategy="fixed", api_only=True, auth_token=self.secret,
            installation_python=sys.executable,
            installation_checks=[{"name": "missing-install-dependency",
                                  "argv": ["{python}", "-I", "-c", "raise SystemExit(19)"]}])
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        code, raw, _ = self.request(receipt["url"] + "/api/jobs", body=json.dumps(selection), headers=self.auth())
        self.assertEqual(code, 202, raw)
        job = json.loads(raw)
        self.assertIn("max_attempts", job)
        self.assertIsNone(job["max_attempts"])
        deadline = time.monotonic() + 60
        while job["status"] in {"queued", "running"} and time.monotonic() < deadline:
            time.sleep(.1)
            job = json.loads(self.request(receipt["url"] + job["status_url"], headers=self.auth())[1])
        self.assertEqual(job["status"], "failed", job)
        self.assertEqual(job["result"]["installation"]["status"], "failed")
        self.assertEqual(job["attempt"], 1)
        saved = json.loads((self.state / "jobs" / "jobs" / job["job_id"] / "config.json").read_text())
        self.assertIsNone(saved["max_attempts"])
        self.assertNotIn("url", job["result"])
        self.assertNotIn(str(self.root), json.dumps(job))

    def test_http_job_cancel_resume_and_private_control_after_service_stop(self):
        runner = self.base / "runner.py"
        runner.write_text(runner.read_text().replace("time.sleep(.2)", "time.sleep(20)"))
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
            allow_execution=True, strategy="fixed", api_only=True, auth_token=self.secret)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        code, raw, _ = self.request(receipt["url"] + "/api/jobs", body=json.dumps(self.selection), headers=self.auth())
        self.assertEqual(code, 202, raw)
        job = json.loads(raw)
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = execution_job_status(self.state, receipt["review_id"], job["job_id"])
            if state["phase"] == "refactoring":
                break
            time.sleep(.05)
        action_body = json.dumps({"operation_contract_digest": self.controller.operation_contract_digest})
        code, raw, _ = self.request(receipt["url"] + job["status_url"] + "/cancel", body=action_body, headers=self.auth())
        self.assertEqual(code, 202, raw)
        # Acceptance and confirmed process shutdown are separate: SIGKILL and
        # descendant reaping can finish after the HTTP response has been sent.
        state = json.loads(raw)
        self.assertIn(state["status"], {"cancelling", "cancelled"})
        deadline = time.monotonic() + 20
        while state["status"] == "cancelling" and time.monotonic() < deadline:
            time.sleep(.05)
            state = execution_job_status(self.state, receipt["review_id"], job["job_id"])
        self.assertEqual(state["status"], "cancelled", state)
        runner.write_text(runner.read_text().replace("time.sleep(20)", "time.sleep(.2)"))
        code, raw, _ = self.request(receipt["url"] + job["status_url"] + "/resume", body=action_body, headers=self.auth())
        self.assertEqual(code, 202, raw)
        stop_execution_review(self.state, receipt["review_id"])
        with self.assertRaises(PermissionError):
            cancel_execution_job(self.state, receipt["review_id"], job["job_id"])
        deadline = time.monotonic() + 20
        while time.monotonic() < deadline:
            state = execution_job_status(self.state, receipt["review_id"], job["job_id"])
            if state["status"] in {"succeeded", "completed_with_gaps", "failed", "cancelled"}:
                break
            time.sleep(.05)
        self.assertEqual(state["status"], "completed_with_gaps", state)

    def test_review_service_stops_once_its_job_needs_nothing_more(self):
        # Before: the service kept running after its job had finished for good.
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
            allow_execution=True, strategy="fixed", api_only=True, auth_token=self.secret)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        code, raw, _ = self.request(receipt["url"] + "/api/jobs", body=json.dumps(self.selection), headers=self.auth())
        self.assertEqual(code, 202, raw)
        job = json.loads(raw)
        directory = self.state / "reviews" / receipt["review_id"]
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline and json.loads((directory / "receipt.json").read_text())["status"] != "stopped":
            time.sleep(.2)
        self.assertEqual(execution_job_status(self.state, receipt["review_id"], job["job_id"])["status"],
                         "completed_with_gaps")
        self.assertEqual(json.loads((directory / "receipt.json").read_text())["status"], "stopped")
        self.assertEqual(json.loads((directory / "process.json").read_text())["status"], "stopped")

    def test_detached_review_lifecycle_and_redacted_local_page(self):
        from test_execution_view import embedded
        receipt = start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                         allow_execution=True, strategy="fixed", public=False)
        self.addCleanup(stop_execution_review, self.state, receipt["review_id"])
        status = execution_review_status(self.state, receipt["review_id"])
        self.assertEqual((status["status"], status["url"]), ("ready", receipt["url"]))
        # The receipt's link is the page with its key; the bare address serves nothing.
        directory = self.state / "reviews" / receipt["review_id"]
        saved, control = json.loads((directory / "receipt.json").read_text()), json.loads((directory / "control.json").read_text())
        self.assertEqual(receipt["url"], saved["local_url"] + "/?key=" + control["page_key"])
        self.assertEqual(saved["url"], saved["local_url"])
        self.assertRegex(saved["local_url"], r"\Ahttp://127\.0\.0\.1:[0-9]+\Z")
        self.assertEqual(self.request(saved["local_url"] + "/")[0], 403)
        self.assertIs(receipt["public"], False)
        code, body, _ = self.request(receipt["url"])
        self.assertEqual(code, 200)
        self.assertIn(b"Submit", body)
        self.assertNotIn("task_effort_enabled", embedded(body.decode())["execution"])
        self.assertEqual(embedded(body.decode())["execution"]["review_id"], receipt["review_id"])
        self.assertNotIn(str(self.root).encode(), body)
        self.assertNotIn(str(self.runner_path if hasattr(self,'runner_path') else self.base / 'runner.py').encode(), body)
        self.assertEqual(stop_execution_review(self.state, receipt["review_id"])["status"], "stopped")
        self.assertEqual(execution_review_status(self.state, receipt["review_id"])["status"], "unavailable")

    def test_owner_authorization_is_required_before_state_creation(self):
        with self.assertRaises(PermissionError):
            start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv)
        self.assertFalse(self.state.exists())
        with self.assertRaises(ValueError):
            start_execution_review(self.root, self.manifest_path, self.state, allow_execution=True, api_only=True)
        self.assertFalse(self.state.exists())
        # A review has no task assessment to configure.
        with self.assertRaisesRegex(TypeError, "task_effort"):
            start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                                   allow_execution=True, strategy="fixed", task_effort={"enabled": False})
        self.assertFalse(self.state.exists())

    def test_service_controller_gets_exactly_the_options_the_owner_started_it_with(self):
        # Before: the service filled options missing from its startup config with defaults that
        # contradicted the owner's call (scope_preset "all", max_attempts 1). That config comes only
        # from start_execution_review over stdin and is never saved.
        from nanolize import execution_server
        for options in ({}, {"max_attempts": 3, "scope_preset": "all", "max_optimization_attempts": 0}):
            spawn, server = Mock(), Mock(url="http://127.0.0.1:12345")
            spawn.Popen.return_value.configure_mock(pid=1, **{"poll.return_value": 1})  # it "exits" at once
            with self.subTest(options=options), patch.object(execution_server, "subprocess", spawn):
                with self.assertRaisesRegex(OSError, "failed to start"):
                    start_execution_review(self.root, self.manifest_path, self.state, runner_argv=self.argv,
                        allow_execution=True, strategy="fixed", api_only=True, auth_token=self.secret, **options)
                payload = spawn.Popen.return_value.stdin.write.call_args.args[0]
                sent = json.loads(payload)["controller"]
                self.assertEqual(sent["max_attempts"], options.get("max_attempts"))
                self.assertEqual(sent["scope_preset"], options.get("scope_preset", "core"))
                self.assertNotIn("task_effort", sent)
                with patch("sys.stdin", SimpleNamespace(buffer=io.BytesIO(payload))), \
                        patch.object(execution_server, "ExecutionController") as controller, \
                        patch.object(execution_server, "ReviewServer", return_value=server):
                    execution_server._worker()
                self.assertEqual(controller.call_args.kwargs, {"allow_execution": True, **sent})
                server.serve_forever.assert_called_once()

    def test_unexpected_submit_errors_are_logged_privately_and_answered_generically(self):
        # Before: a bare 503 and nothing in service.log, so the bug left no trace.
        server = self.serve()
        log = io.StringIO()
        with patch.object(self.controller, "submit", side_effect=TypeError("private detail")), \
                patch("sys.stderr", log):
            status, raw, _ = self.request(server.url + "/api/jobs", body=json.dumps(self.selection),
                                          headers=self.auth())
        self.assertEqual(status, 503)
        self.assertNotIn(b"private", raw)
        self.assertIn("Traceback", log.getvalue())
        self.assertIn("TypeError: private detail", log.getvalue())


if __name__ == "__main__":
    unittest.main()
