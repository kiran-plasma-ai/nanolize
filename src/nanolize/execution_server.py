# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Owner-configured review service with a bounded public Submit gateway.

Private API credentials and owner controls remain on loopback. Public browser
sessions can submit only the owner's fixed review, within its configured quota.

Loopback is no proof of who asks: every process on the machine reaches the port. So the local
page is served only to who holds its key, which is part of the link the review gives when it
starts (ReviewHandler._page), and an owner's submission without the page names the review's
submit code beside the control token (ReviewServer.owner_refusal).
"""
from __future__ import annotations

import argparse
import hashlib
import http.client
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hmac
import json
import math
import os
from pathlib import Path
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from urllib.error import HTTPError, URLError
from urllib.parse import parse_qs
from urllib.request import ProxyHandler, Request, build_opener
import uuid

from .modes import carried_names, validate_selection
from .execution_readiness import CERTAIN_FAILURES, ReadinessBlocked
from .scope_check import PLAN_REPORTS, ScopeBlocked
from .kept_names import KeptNamesDropped
from .execution_backends import FileLocksUnsupported, require_file_locks
from .execution import (ENDED, FREEZE_INTERRUPTED, CheckpointInvalid, ExecutionController, FreezeInterrupted,
                        IdempotencyConflict, JobBudgetExceeded, SelectionUnreadable,
                        OwnerStopped, ResumeUnavailable, RunnerArgvRefused, RuntimeMismatch, SourceVersionChanged,
                        AwaitingAnswer, SubmissionRefused, TokenBudgetExceeded, other_code)
from .public_view import _PUBLIC_NOTES, _public_plan, _public_scope_check
from .records import digest as _digest, read_json, write_json
from .confinement import detached_environment
from .repair_policy import DEFAULT_MAX_BEHAVIOR_REPAIRS, DEFAULT_MAX_OPTIMIZATION_ATTEMPTS
from .verification import _require_execution
from .viewer import _human_payload, write_capability_view

MAX_BODY = 64 * 1024
CHAT_MAX_BODY = 1024 * 1024
CHAT_RUNS = 2  # chat messages one review answers at once (each is an agent run of minutes); the next is asked to wait
# The review page's question for advice (ReviewHandler._advice): a few whole selections its agent proposes, each
# for a use it names. One run at a time for a review; the answer is kept with the review and given again.
ADVICE_ROUTE = "/api/advice"
ADVICE_MAX_BODY = 256 * 1024
ADVICE_WAIT = 720  # seconds a request waits for a run of the advice that another request started
# Asked by the review's own page on this machine: the places of the references between capabilities
# (ReviewHandler._structure). Not among the routes a public review's gateway forwards.
STRUCTURE_ROUTE = "/api/structure"
JOB_CHECK_SECONDS = 5.0  # How often a review service checks whether its jobs still need it.
# What a review's page holds as data (the plan as the page shows it, and the page's routing), saved once
# beside the page when the review starts: the run's overview page draws the capabilities from it
# before a job exists (run_dashboard.run_plan), without taking the page apart for it.
PLAN_RECORD = "review-plan.json"
# What the owner's own submission may name (submit_execution_review, _owner_selection), who it is to the
# public gateway (no browser session reads as it, so no browser controls its job), and how long
# its caller waits for the service to plan the selection, audit it and launch the worker.
OWNER_CHOICE = ("scope_preset", "locked", "excluded", "retain_percent")
OWNER_SESSION = "owner"
SUBMIT_SECONDS = 600
# A review's submit code: what a submission without the page names beside the control token. Twelve
# characters that are not mistaken for one another when they are read off a terminal and typed, in
# three groups. The review's state keeps a salted digest of it, never the code. After this many
# wrong codes the review takes no submission without its page any more.
CODE_ALPHABET = "ABCDEFGHJKLMNPQRSTUVWXYZ23456789"
CODE_ATTEMPTS = 5
LOCAL_URL = re.compile(r"http://127\.0\.0\.1:[0-9]{1,5}\Z")
# Owner-only startup carries the full private knowledge library and check
# contracts, unlike the small public selection API. Match saved config limits.
MAX_CONFIG_BYTES = 32 * 1024 * 1024
# A review service listens on loopback. Its control channel is opened directly, never through a
# proxy the environment names (http_proxy): a proxy would be handed the control token, which stops
# the review and starts its jobs, and its answer would be taken for the service's.
_LOOPBACK = build_opener(ProxyHandler({}))
REVIEW_ID = re.compile(r"[a-f0-9]{32}\Z")
JOB_ID = re.compile(r"[a-f0-9]{32}\Z")
_CHILDREN = {}


def _object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("Duplicate JSON keys are not accepted")
        result[key] = value
    return result


def _json(data):
    def constant(value):
        raise ValueError("JSON numbers must be finite")
    return json.loads(data, object_pairs_hook=_object, parse_constant=constant)


def _code_digest(salt, code):
    """The digest a review keeps of its submit code, of the code as it may be typed: neither its
    case nor its hyphens and spaces count."""
    plain = "".join(code.split()).replace("-", "").upper()
    return hashlib.sha256((salt + ":" + plain).encode("utf-8", "replace")).hexdigest()


def new_submit_code():
    """A new submit code and what a review keeps of it: (code, {"salt", "sha256"})."""
    letters = "".join(secrets.choice(CODE_ALPHABET) for _ in range(12))
    code, salt = "-".join(letters[start:start + 4] for start in (0, 4, 8)), secrets.token_hex(16)
    return code, {"salt": salt, "sha256": _code_digest(salt, code)}


def _worker_config(stream):
    payload = stream.readline(MAX_CONFIG_BYTES + 1)
    if len(payload) > MAX_CONFIG_BYTES:
        raise ValueError("Review startup configuration exceeds the 32 MiB limit")
    return _json(payload)


class ReviewServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, controller, *, port=0, api_only=False, auth_token=None,
                 control_token=None, document=None, public=False, page_key=None, submit=None, store=None,
                 scope_record=None, directory=None, candidates=None):
        if type(port) is not int or not 0 <= port <= 65535:
            raise ValueError("port must be between 0 and 65535")
        if api_only and (not isinstance(auth_token, str) or len(auth_token) < 32):
            raise ValueError("API-only mode requires a private bearer token of at least 32 characters")
        if auth_token is not None and (not isinstance(auth_token, str) or any(c.isspace() for c in auth_token)):
            raise ValueError("Bearer tokens cannot contain whitespace")
        self.controller = controller
        self.api_only = bool(api_only)
        self.auth_token = auth_token or secrets.token_urlsafe(48)
        self.control_token = control_token or secrets.token_urlsafe(48)
        self.cookie_token = secrets.token_urlsafe(48)
        self.cookie_name = "nanolize_review_" + secrets.token_hex(6)
        # The local page is served, and its cookie given, only to who holds this key (_page).
        self.page_key = page_key or secrets.token_urlsafe(32)
        # What the review keeps of its submit code (new_submit_code); a service without one takes
        # no submission without its page. The wrong codes are counted for the service's lifetime,
        # which is the review's.
        self.submit, self.wrong_codes, self.code_lock = submit, 0, threading.Lock()
        self.document = document
        self.ready = True
        # For the owner's own submission (/_control/submit): whether the review is public and, once
        # the service has made it, the public gateway, whose job quota that submission passes like a
        # browser's.
        self.public, self.gateway = bool(public), None
        # One selection is one job, whoever submits it first (ReviewHandler._known): submissions are
        # taken one at a time, a job counts as this service's when it was created after this moment,
        # and the jobs the owner's own submissions started are kept, for the page's Submit to find.
        self.started = time.time()
        self.submitting = threading.Lock()
        self.owner_jobs = set()
        # The review's own directory (its owner.json names the profiles its jobs carry: keeping), or None for
        # a service that was given none; and the profiles this service holds, its review's first.
        self.directory = Path(directory) if directory is not None else None
        self.profiles = [getattr(controller, "_profile", None)]
        # What else of the original could be kept as it is, as the review read it when it started and its page
        # lists it (keep_rule.candidates): told to the review's agent, which is asked what to keep so.
        self.candidates = candidates if isinstance(candidates, list) else None
        # The agent's advice for this review (review_chat.advise): what it answered last, kept in the review's
        # directory and given again to whoever asks; one run at a time (advising), and what a run that is under
        # way is known by (``status`` "running").
        self.advising = threading.Lock()
        self.advice = self._kept_advice()
        self.chat_slots = threading.BoundedSemaphore(CHAT_RUNS)
        self.closing = threading.Event()  # the service stops: a chat's agent run ends with it (chat_guard)
        # The directory of the structure indexes (<state_root>/code-index), where the binding report of
        # this review's manifest is; None for a service that was given none. What the page on this
        # machine is told of it is worked out once (structure): the manifest of a review does not change.
        self.store = Path(store) if store is not None else None
        self.details, self.details_seen, self.details_lock = None, None, threading.Lock()
        # The review's own record of the scope check it made when it started (scope_check.JOB_RECORD in the
        # review's directory), or None: its findings are told to the same page, read once (the record is
        # written before the service starts and never again).
        self.scope_record = Path(scope_record) if scope_record is not None else None
        self.findings = False  # False: not read yet; None: the review made no check
        super().__init__(("127.0.0.1", port), ReviewHandler)
        self.url = "http://127.0.0.1:" + str(self.server_address[1])
        self.page_url = self.url + "/?key=" + self.page_key  # what a person opens

    def keeping(self, names):
        """The controller that takes a submission which keeps the capabilities ``names`` as the
        original's code (a selection's ``carried``): this review's own for none, else this review
        made again on the manifest that carries them (ExecutionController.keeping). Its jobs are
        this review's: its profile joins the review's record (owner.json: ``kept_profiles``), by
        which the run page, the commands and this service know a job as the review's (owner_profiles).
        Called with ``submitting`` held: one submission at a time makes a review again."""
        if not names:
            return self.controller
        made = self.controller.keeping(names)
        if made._profile not in self.profiles:
            self.profiles.append(made._profile)
            if self.directory is not None:
                record = read_json(self.directory / "owner.json")
                record["kept_profiles"] = sorted({*owner_profiles(record), made._profile} - {record["owner_profile"]})
                write_json(self.directory / "owner.json", record)
        return made

    def _kept_advice(self):
        """The advice this review's agent gave last, as its directory keeps it; {"status": "none"} where
        there is none, or none that can be read."""
        from .review_chat import ADVICE_RECORD
        try:
            saved = read_json(self.directory / ADVICE_RECORD)
        except (OSError, ValueError, TypeError):
            return {"status": "none"}
        if not isinstance(saved, dict) or saved.get("status") != "done" or not isinstance(saved.get("options"), list):
            return {"status": "none"}
        return saved

    def advise(self, selection, language, again=False):
        """The advice of this review's agent (review_chat.advise), as {"status": "done", "options",
        "language", "time"} or {"status": "failed", "error"}. What it answered last is given again,
        without a run, to a request in the same language that does not ask for another (``again``).
        One run at a time: a request that comes while one runs waits for it and reads its answer.
        A run counts among the review's chat runs (chat_slots); OverflowError where they are all
        busy, TimeoutError where the run another request started does not end in ADVICE_WAIT."""
        from .review_chat import ADVICE_RECORD, advise
        if not self.advising.acquire(timeout=ADVICE_WAIT):
            raise TimeoutError("The agent is still working on its advice")
        try:
            known = self.advice
            if known.get("status") == "done" and known.get("language") == language and not again:
                return known
            if self.closing.is_set() or not self.chat_slots.acquire(blocking=False):
                raise OverflowError("The agent is answering other messages")
            self.advice = {"status": "running", "language": language}
            try:
                answer = advise(self.controller, selection, language=language, guard=self.chat_guard, candidates=self.candidates)
            except BaseException:
                self.advice = known if known.get("status") == "done" else {"status": "none"}
                raise
            finally:
                self.chat_slots.release()
            if "options" not in answer:
                # What it had answered before stays the review's advice: a run that failed takes nothing away.
                self.advice = known if known.get("status") == "done" else {"status": "none"}
                return {"status": "failed", "error": answer["error"]}
            self.advice = {"status": "done", "language": language, "options": answer["options"], "time": time.time(),
                           **({"dropped": answer["dropped"]} if answer.get("dropped") else {})}
            if self.directory is not None:
                write_json(self.directory / ADVICE_RECORD, self.advice)
            return self.advice
        finally:
            self.advising.release()

    def owning(self, job_id):
        """The controller that owns the job ``job_id`` of this review: the review's own, or the review
        made again with capabilities kept (keeping) that started it. KeyError for another review's
        job in the shared state root, and for a job that is not there."""
        kept = getattr(self.controller, "_kept", None)
        for controller in (self.controller, *(kept.values() if isinstance(kept, dict) else ())):
            try:
                controller._job(job_id)
                return controller
            except (ValueError, OSError):
                continue
        try:  # a job of a review made again that this service no longer holds (it made others since)
            controller = ExecutionController.from_saved(self.controller.state_root, job_id, allow_execution=True)
        except (ValueError, OSError, KeyError):
            raise KeyError(job_id) from None
        if controller._profile not in self.profiles:
            raise KeyError(job_id)
        return controller

    def owner_refusal(self, code):
        """Why a submission without the page that names ``code`` is not taken; None when the code is
        this review's.

        The control token alone starts no job: whatever reads the review's state as the owner has
        it. The code is given once, when the review starts, to the person at the terminal or, for
        a run its owner started as unattended, in the receipt (start_execution_review), and only
        its digest is kept. A wrong code is counted; after CODE_ATTEMPTS of them every further
        submission without the page is refused, the right code included, so that the code cannot
        be found by trying. The page's Submit does not pass here."""
        with self.code_lock:
            if not isinstance(self.submit, dict):
                return "This review has no submit code; submit on its page"
            if self.wrong_codes >= CODE_ATTEMPTS:
                return ("This review takes no submission without its page any more: %d wrong submit codes were "
                        "given. Submit on its page, or start a new review" % CODE_ATTEMPTS)
            if not isinstance(code, str) or not code.strip():
                return ("A submit code is required. The review gave it when it started: nanolize review prints "
                        "it on its terminal, and a review started for an unattended run (unattended) has it "
                        "in its receipt. Without it a person submits on the review's page")
            given = _code_digest(self.submit["salt"], code)
            if hmac.compare_digest(given.encode(), self.submit["sha256"].encode()):
                return None
            self.wrong_codes += 1
            return ("The submit code is not this review's (wrong code %d of %d; after the last one the review "
                    "takes no submission without its page)" % (self.wrong_codes, CODE_ATTEMPTS))

    def structure(self):
        """What this review's own page is told beyond what a page that may be shared holds: the places
        of each relation, the hint pairs and the unindexed files (structure_details.local_details),
        and the findings of the scope check the review made (structure_details.scope_findings). An
        answer that has them is kept for good. One that has none is kept for as long as the store
        holds the same report files (their names, sizes and times): a report written later is
        found, and a page that is loaded again does not make the service read every report again."""
        from . import structure_details
        with self.details_lock:
            if self.findings is False:
                self.findings = structure_details.scope_findings(self.scope_record, self.controller.plan)
            if self.details is None or not self.details["available"]:
                seen = structure_details.listing(self.store)
                if self.details is None or seen != self.details_seen:
                    self.details, self.details_seen = structure_details.local_details(self.controller.plan, self.store), seen
            # The findings of the review's scope check stand beside the places, whether there are places or not:
            # a check made without an index has findings, and a manifest that is not bound has no binding report.
            return {**self.details, **({"scope_check": self.findings} if self.findings else {})}

    def chat_guard(self):
        """Polled by a chat's agent run: once the service stops, nobody reads its answer."""
        if self.closing.is_set():
            raise OSError("The review service stopped")

    def end_chats(self, seconds=10):
        """Stop answering chat messages and wait, at most ``seconds``, for the agent runs under way
        to be gone: each sees ``closing`` and ends its process, so none outlives the service."""
        self.closing.set()
        deadline = time.monotonic() + seconds
        for _ in range(CHAT_RUNS):
            self.chat_slots.acquire(timeout=max(0.0, deadline - time.monotonic()))


class ReviewHandler(BaseHTTPRequestHandler):
    server_version = "nanolize"
    sys_version = ""

    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def log_message(self, *args):
        pass  # No cookies, request bodies, bearer tokens or local paths in logs.

    def _send(self, code, data, *, cookie=False):
        if isinstance(data, dict) and "worker" in (data.get("executor") or {}) and self._visitor():
            # Where a job's worker runs is its owner's to know (ExecutionController._status: the worker's
            # host, and this machine's in the sentence). A public review's visitor gets the job without it.
            data = {**data, "executor": {key: value for key, value in data["executor"].items() if key != "worker"}}
        raw = data if isinstance(data, bytes) else json.dumps(data, allow_nan=False).encode()
        self.send_response(code)
        self.send_header("Content-Type", "text/html; charset=utf-8" if isinstance(data, bytes) else "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "same-origin")
        self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; font-src data:; img-src data:; connect-src 'self'; base-uri 'none'; frame-ancestors 'none'")
        if cookie:
            self.send_header("Set-Cookie", f"{self.server.cookie_name}={self.server.cookie_token}; HttpOnly; SameSite=Strict; Path=/")
        self.end_headers()
        self.wfile.write(raw)

    def _error(self, code, message):
        self._send(code, {"error": message})

    def _loopback(self):
        hosts = {"127.0.0.1:" + str(self.server.server_port), "localhost:" + str(self.server.server_port)}
        forwarded = any(key.lower().startswith(("x-forwarded-", "cf-")) or key.lower() == "forwarded" for key in self.headers)
        return len(self.headers.get_all("Host", [])) == 1 and self.headers.get("Host") in hosts and not forwarded

    def _bearer(self, token):
        values = self.headers.get_all("Authorization", [])
        return len(values) == 1 and hmac.compare_digest(values[0].encode(), ("Bearer " + token).encode())

    def _cookie(self):
        """Whether the request carries the cookie this service gave with its page."""
        cookie = SimpleCookie()
        try:
            cookie.load(self.headers.get("Cookie", ""))
        except Exception:
            return False
        value = cookie.get(self.server.cookie_name)
        return bool(value) and hmac.compare_digest(value.value.encode(), self.server.cookie_token.encode())

    def _keyed(self, query):
        """Whether the query of a request for the page names the page's key, once."""
        try:
            keys = parse_qs(query, keep_blank_values=True, strict_parsing=bool(query), max_num_fields=8).get("key", [])
        except ValueError:
            return False
        return len(keys) == 1 and hmac.compare_digest(keys[0].encode(), self.server.page_key.encode())

    def _page(self, query):
        """GET /: the review page with its cookie, for who holds the page's key or already has the
        cookie (a reload). Every process on the machine reaches a loopback port, and the cookie is
        what the page's Submit and its chat are authorized by: given to whoever asks, it would let
        any of them start the owner's job. The key is in the link the review gives when it starts."""
        if not self._loopback():
            return self._error(403, "Open this review directly through its loopback URL")
        if not self._keyed(query) and not self._cookie():
            return self._send(403, b"<!doctype html><meta charset=\"utf-8\"><title>nanolize</title><p>Open this "
                                   b"review through the link nanolize gave when it started: the link carries the "
                                   b"page's key.</p>")
        return self._send(200, self.server.document, cookie=True)

    def _authorized(self, mutation=False):
        if self._bearer(self.server.auth_token):
            return True
        if self.server.api_only or not self._loopback() or not self._cookie():
            return False
        if mutation:
            expected = "http://" + self.headers["Host"]
            return self.headers.get_all("Origin", []) == [expected]
        origin = self.headers.get("Origin")
        return origin is None or origin == "http://" + self.headers["Host"]

    def do_GET(self):
        if self.path == "/_control/status":
            if not self._loopback() or not self._bearer(self.server.control_token):
                return self._error(401, "Local owner control authorization required")
            return self._send(200, {"status": "ready", "url": self.server.url, "api_only": self.server.api_only})
        route, _, query = self.path.partition("?")
        if route == "/" and not self.server.api_only:
            return self._page(query)
        if self.path == STRUCTURE_ROUTE and not self.server.api_only:
            return self._structure()
        if not self.path.startswith("/api/"):
            return self._error(404, "Route not found")
        if not self._authorized():
            return self._error(401, "Execution service authorization required")
        if self.path == "/api/health":
            return self._send(200, {"ready": self.server.ready,
                "operation_contract_digest": self.server.controller.operation_contract_digest})
        if self.path == ADVICE_ROUTE and not self.server.api_only:
            return self._send(200, self.server.advice)  # what the agent advised last, or that it is at work: no run
        prefix = "/api/jobs/"
        if self.path.startswith(prefix) and JOB_ID.fullmatch(self.path[len(prefix):]):
            try:
                job_id = self.path[len(prefix):]
                return self._send(200, self.server.owning(job_id).status(job_id))
            except (KeyError, FileNotFoundError, ValueError, OSError):
                return self._error(404, "Job not found")
            except RuntimeError:
                return self._error(503, "Executor status is temporarily unavailable; no new job was submitted")
        return self._error(404, "Route not found")

    def _structure(self):
        """GET /api/structure: where the references between capabilities are (file, line, symbol),
        the pairs the index only guessed at and the files it has no entry for, for this review's own
        page on this machine and for nobody else.

        A public review's visitors never get it. Their gateway forwards the routes it names and no
        other (public_review.PublicReviewHandler), and this one is not among them; and whatever the
        gateway brings comes with this service's token, which is refused here whoever sends it: the
        one thing that opens the route is the cookie this service gave with its page, on a request
        that came directly over loopback (the page itself, or the run page that relays for it)."""
        if "Authorization" in self.headers or not self._loopback():
            return self._error(403, "Structure details are served to this review's own page on this machine only")
        if not self._cookie():  # 401 like the other routes: the run page that relays fetches the page's cookie again
            return self._error(401, "Open this review through the link nanolize gave when it started")
        # The page's own request, not another page's in the same browser. A page on another port of this
        # machine is the same site to a cookie: its request arrives with the cookie and, sent "no-cors",
        # without an Origin. A browser says what a request is (Sec-Fetch-Site); a client that is none says
        # nothing and has to hold the cookie itself.
        if (self.headers.get_all("Origin", []) not in ([], ["http://" + self.headers["Host"]])
                or self.headers.get_all("Sec-Fetch-Site", []) not in ([], ["same-origin"], ["none"])):
            return self._error(403, "Cross-origin request refused")
        try:
            return self._send(200, self.server.structure())
        except Exception:
            traceback.print_exc()  # into the review's private service.log; the page offers no example
            return self._error(503, "Structure details are not available")

    def _chat(self):
        """The review page's chat (review_chat.py); same authorization as Submit, never starts a job."""
        if not self._authorized(mutation=True):
            return self._error(401, "Execution service authorization required")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdigit():
            return self._error(400, "One bounded Content-Length is required")
        if int(lengths[0]) > CHAT_MAX_BODY:
            return self._error(413, "Conversation exceeds 1 MiB")
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            return self._error(415, "Use application/json")
        from .review_chat import reply
        try:
            raw = self.rfile.read(int(lengths[0]))
            if len(raw) != int(lengths[0]):
                raise ValueError("Incomplete conversation")
            body = _json(raw)
            if not isinstance(body, dict) or set(body) not in ({"messages", "selection"}, {"messages", "selection", "focused"}):
                raise ValueError("Expected messages and selection")
        except (ValueError, UnicodeError):
            return self._error(400, "Invalid chat request; reload the review")
        # Each message is an agent run that the owner pays for: a review answers a few at once, and
        # a page (or anything else that reaches this route) that sends more is asked to wait.
        if self.server.closing.is_set() or not self.server.chat_slots.acquire(blocking=False):
            return self._error(429, "The agent is still answering other messages; send this one again in a moment")
        try:
            try:
                answer = reply(self.server.controller, body["messages"], body["selection"], body.get("focused"),
                               guard=self.server.chat_guard, candidates=self.server.candidates)
            finally:
                self.server.chat_slots.release()  # before the answer goes out: the page's next message finds the place free
        except (ValueError, UnicodeError):
            return self._error(400, "Invalid chat request; reload the review")
        except Exception:
            traceback.print_exc()  # into the review's private service.log
            return self._error(503, "The chat agent is not available")
        return self._send(200, answer)

    def _advice(self):
        """The review page's request for advice (review_chat.advise): a few whole selections the
        review's agent proposes, each for a use it names. Same authorization as Submit; it starts
        no job. The body names the selection the page shows (``selection``), the page's language
        (``language``) and whether the agent is to be asked again though it has answered (``again``)."""
        if not self._authorized(mutation=True):
            return self._error(401, "Execution service authorization required")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdigit():
            return self._error(400, "One bounded Content-Length is required")
        if int(lengths[0]) > ADVICE_MAX_BODY:
            return self._error(413, "Request exceeds 256 KiB")
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            return self._error(415, "Use application/json")
        from .review_chat import LANGUAGES, _selection
        try:
            raw = self.rfile.read(int(lengths[0]))
            if len(raw) != int(lengths[0]):
                raise ValueError("Incomplete request")
            body = _json(raw)
            if not isinstance(body, dict) or set(body) - {"selection", "language", "again"} or "selection" not in body:
                raise ValueError("Expected a selection")
            selection, language, again = _selection(body["selection"]), body.get("language", "en"), body.get("again", False)
            if language not in LANGUAGES or type(again) is not bool:
                raise ValueError("Expected a language and whether to ask again")
        except (ValueError, UnicodeError):
            return self._error(400, "Invalid request for advice; reload the review")
        try:
            return self._send(200, self.server.advise(selection, language, again))
        except (OverflowError, TimeoutError):
            return self._error(429, "The agent is still answering; ask for its advice again in a moment")
        except (ValueError, UnicodeError):
            return self._error(400, "Invalid request for advice; reload the review")
        except Exception:
            traceback.print_exc()  # into the review's private service.log
            return self._error(503, "The review's agent is not available")

    def do_POST(self):
        if self.path == "/_control/stop":
            if not self._loopback() or not self._bearer(self.server.control_token):
                return self._error(401, "Local owner control authorization required")
            self._send(200, {"status": "stopped"})
            threading.Thread(target=self.server.shutdown, daemon=True).start()
            return
        if self.path == "/_control/submit":
            return self._owner_submit()
        if self.path == "/api/chat" and not self.server.api_only:
            return self._chat()
        if self.path == ADVICE_ROUTE and not self.server.api_only:
            return self._advice()
        action = re.fullmatch(r"/api/jobs/([a-f0-9]{32})/(cancel|resume|cleanup|answer)", self.path)
        if self.path != "/api/jobs" and not action:
            return self._error(404, "Route not found")
        if not self._authorized(mutation=True):
            return self._error(401, "Execution service authorization required")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdigit():
            return self._error(400, "One bounded Content-Length is required")
        count = int(lengths[0])
        if count > MAX_BODY:
            return self._error(413, "Selection exceeds 64 KiB")
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            return self._error(415, "Use application/json")
        keys = self.headers.get_all("Idempotency-Key", [])
        if not action and len(keys) != 1:
            return self._error(400, "One Idempotency-Key is required")

        def read():
            body = self.rfile.read(count)
            if len(body) != count:
                raise ValueError("Incomplete selection")
            return _json(body)
        return self._send(*self._perform(action, read, None if action else keys[0], visitor=self._visitor()))

    def _visitor(self):
        """Whether the request is a public review's visitor's: its gateway brings every request with
        this service's token and marks it (public_review.VISITOR). The owner's page and the owner's
        own clients are the owner. The mark only ever takes the owner's word away."""
        from .public_review import VISITOR
        return self._bearer(self.server.auth_token) and self.headers.get_all(VISITOR, []) == ["1"]

    def _perform(self, action, read, key=None, owner=False, visitor=False):
        """Run a submission (``action`` is None) or a job action: (HTTP status, answer), the job's
        record or the refusal in words a browser may read. ``read`` returns the request's JSON
        object and ``key`` is a submission's idempotency key.

        The page's Submit (POST /api/jobs), the public gateway behind a public page and the owner's
        own submission (/_control/submit) all end here, so every job starts through the same checks.
        ``owner`` adds the refusal's own words to the answer (``detail``): they may name paths, so
        only the owner's control channel asks for them and a browser never reads them. ``visitor``
        (_visitor): the cancel or resume is a public visitor's, so it neither records the owner's
        stop nor undoes it (ExecutionController.cancel, resume)."""
        def refused(code, message, error=None):
            return code, {"error": message, **({"detail": _reason(error)} if owner and error is not None else {})}
        try:
            selection = read()
            if not isinstance(selection, dict):
                raise ValueError("Expected an object")
            digest = selection.pop("operation_contract_digest", None)
            # Beside a submission's selection and no part of it: the written reason for starting a
            # selection the scope check would refuse (ExecutionController.submit).
            reason = None if action else selection.pop("scope_reason", None)
            # An answer to the controller's question names the question and says the answer (ExecutionController.answer).
            said = (selection.pop("request_id", None), selection.pop("answer", None)) if action and action.group(2) == "answer" else None
            if action and selection:
                raise ValueError("Job control accepts only the operation contract identity")
            if not action:
                validate_selection(selection, current=True)
            from .operations import require_operation_contract, OperationContractMismatch
            try:
                require_operation_contract(digest, expected=self.server.controller.operation_contract_digest)
            except OperationContractMismatch:
                return 409, {"code": "operation_contract_mismatch",
                    "error": "Operation contract changed or is missing; reload this review before submitting"}
            if said is not None:
                # The owner's alone: a visitor of a public review answers nothing for them. It runs nothing, and its
                # refusals are the tool's own bounded words (a request id, never a path).
                if visitor:
                    return 403, {"error": "Only the job's owner answers its controller's question"}
                try:
                    return 200, self.server.owning(action.group(1)).answer(action.group(1), *said)
                except (FileNotFoundError, KeyError):
                    return 404, {"error": "Job not found"}
                except ValueError as error:
                    return 409, {"error": str(error)[:300]}
            if action:
                try:
                    controller = self.server.owning(action.group(1))
                    return 202, getattr(controller, action.group(2))(
                        action.group(1), **({"visitor": True} if visitor and action.group(2) != "cleanup" else {}))
                except (FileNotFoundError, KeyError):
                    return 404, {"error": "Job not found"}
                except (ValueError, JobBudgetExceeded) as error:
                    adopted = isinstance(error, RuntimeMismatch) and _taken_elsewhere(self.server.controller, action.group(1))
                    return 409, {"error": _control_refusal(error, bool(adopted))}
            with self.server.submitting:
                # A selection that keeps capabilities as the original's (``carried``) is taken by this review
                # made again on the manifest that carries them (ReviewServer.keeping), and is then a selection
                # of that manifest: the page made it over the review's own, which is checked here.
                # What those capabilities' files name of what the selection drops holds the submission back before
                # the review is made again for them (which takes a while on a large repository): kept_names.
                if carried_names(selection):
                    self.server.controller.kept_names_checked(selection, reason)
                controller = self.server.keeping(carried_names(selection))
                selection.pop("carried", None)
                if controller is not self.server.controller:
                    if selection["manifest_sha256"] != self.server.controller._plan["manifest_sha256"]:
                        raise ValueError("Selection manifest hash does not match the owner's fixed review")
                    selection["manifest_sha256"] = controller._plan["manifest_sha256"]
                known = self._known(selection, owner)
                if known is not None:  # answered like a repeated request: the job, and nothing is started
                    owns = self.server.owning(known)
                    return 202, owns.with_ways(owns.status(known))
                record = controller.submit(selection, key, operation_contract_digest=digest,
                                           **({} if reason is None else {"scope_reason": reason}))
                if owner and JOB_ID.fullmatch(str(record.get("job_id", ""))):
                    self.server.owner_jobs.add(record["job_id"])
                return 202, record
        except (IdempotencyConflict, SourceVersionChanged) as error:
            return refused(409, "The review changed or this request key already belongs to another selection", error)
        except ReadinessBlocked as error:  # its text is the whole reason: codes and capabilities, no path
            message = _readiness_refusal(error.issues)
            # The owner's channel alone is told which checks and files those are, in the audit's words.
            return 422, {"error": message,
                         **({"detail": message + " " + " ".join(error.details)} if owner and error.details else {})}
        except ScopeBlocked as error:
            # The scope check refuses the selection (the switch says block). In classes and counts for any
            # reader, with the code a page asks a written reason by; the findings, which name files, go to
            # the owner's channel alone.
            # For the owner: the findings, and what to keep so that none of them is left (the check's closing).
            closing = getattr(error, "closing", None)
            return 422, {"code": "scope_check_blocked", "error": str(error), **_refused_check(error),
                         **({"detail": str(error) + ". The findings: " + "; ".join(error.details)
                             + ("" if closing is None else ". A submission with locked " + json.dumps(closing["locked"])
                                + " keeps what the kept files use (closing: " + str(closing.get("status")) + ")")}
                            if owner and error.details else {})}
        except KeptNamesDropped as error:
            # Kept code of the selection names code that it drops. Held back like a finding of the scope check
            # and by its code, so every client asks for the written reason the same way (the page's field,
            # scope_reason elsewhere); the sentence names capabilities, and the files and lines go to the owner.
            # ``kept_names``: who names what, in capability ids, for a page that says it in its own language.
            return 422, {"code": "scope_check_blocked", "error": str(error), "kept_names": error.holders,
                         **({"detail": str(error) + ". The names: " + "; ".join(error.details)} if owner and error.details else {})}
        except RunnerArgvRefused as error:  # an owner setting; its private detail names paths
            return refused(409, "This job cannot start: " + RunnerArgvRefused.public_reason, error)
        except SubmissionRefused as error:
            # A setting of the review or a lack of the manifest, for this selection (another one may retain the
            # check that this one lacks). The sentence names settings and no path
            # (execution.submission_refusals), so whoever pressed Submit reads why.
            return 422, {"code": "submission_refused", "error": "This selection cannot start a job: " + str(error)}
        except SelectionUnreadable as error:
            # The selection keeps files of the original that could not be read or parsed. Whoever pressed Submit
            # reads how many, and which capabilities to leave out; the files' names, which the refusal's own
            # words hold, go to the owner's channel alone.
            return 422, {"code": "selection_unreadable", "error": error.public,
                         **({"detail": str(error)} if owner else {})}
        except (ValueError, UnicodeError, FileNotFoundError, KeyError) as error:
            return refused(400, "Invalid selection; reload the current review and use its exported scope", error)
        except PermissionError as error:
            return refused(403, "Execution was not enabled by the owner", error)
        except FileLocksUnsupported as error:  # an owner setting; its private detail names paths
            traceback.print_exc()
            return refused(503, "This job cannot start: " + FileLocksUnsupported.public_reason, error)
        except Exception as error:
            traceback.print_exc()  # into the review's private service.log; the browser gets no detail
            return refused(503, "The execution service could not accept this job", error)

    def _known(self, selection, owner):
        """The job this review already has for ``selection`` (validated), or None.

        The controller knows a request by its key only, and the page's key is random, so the page's
        Submit and the owner's submission would each start a job for the same selection. For the
        owner's submission the job is the newest one this service created with that selection,
        whoever submitted it. For the page's Submit it is only a job the owner's submission
        started: among its own requests the page starts a job for each, as it always did. A public
        page's Submit reaches here through its gateway, which gives a browser such a job as a
        repeat: it never makes that browser the job's owner (public_review.PublicReviewServer.submit)."""
        controller, server = self.server.controller, self.server
        if not owner and not server.owner_jobs:
            return None
        jobs = controller.state_root / "jobs"
        names = [path.parent.name for path in jobs.glob("*/public.json")] if owner else sorted(server.owner_jobs)
        newest = None
        for name in names:
            try:
                job = read_json(jobs / name / "config.json")
            except (OSError, ValueError):
                continue  # another review's job that is being written; this service's are whole (submitting)
            created = job.get("created_epoch", 0)
            # Never the draft job of a pair: it was made with its main job, which is the run's job.
            if (job.get("owner_profile") in server.profiles and created >= server.started
                    and (job.get("pair") or {}).get("role") != "draft"
                    and _same_selection(job.get("selection"), selection)
                    and (newest is None or created > newest[0])):
                newest = (created, name)
        return newest and newest[1]

    def _owner_submit(self):
        """POST /_control/submit: the owner's own submission, for a run nobody attends, over the
        private channel review-status and review-stop use (loopback and the control token kept in
        the review's state), and with the review's submit code (ReviewServer.owner_refusal): the
        token is read by whatever reads the review's state, the code was given once to who started
        the review. The body names the code and a choice as the page offers it (_owner_selection);
        the selection the page would send for it then goes the page's way. A public review's gateway
        takes it like a browser's, so its job quota counts it and a selection it already knows is
        answered with that job; a local review, which has no quota, takes it as its own page's
        Submit. A selection this review already has a job for is answered with that job, whichever
        of the two submitted it first (_known), and the request is keyed by the review's control
        token and the selection, so a repeat never starts another. No job starts here by any other
        route."""
        if not self._loopback() or not self._bearer(self.server.control_token):
            return self._error(401, "Local owner control authorization required")
        lengths = self.headers.get_all("Content-Length", [])
        if "Transfer-Encoding" in self.headers or len(lengths) != 1 or not lengths[0].isdigit():
            return self._error(400, "One bounded Content-Length is required")
        count = int(lengths[0])
        if count > MAX_BODY:
            return self._error(413, "Selection exceeds 64 KiB")
        if self.headers.get("Content-Type", "").split(";", 1)[0].strip().lower() != "application/json":
            return self._error(415, "Use application/json")
        controller, gateway = self.server.controller, self.server.gateway
        if self.server.public and gateway is None:  # its quota is not there yet to count this job
            return self._error(503, "This public review is still starting; submit once review-status reports it ready")
        try:
            body = self.rfile.read(count)
            if len(body) != count:
                raise ValueError("Incomplete submission")
            choice, reason = _json(body), None
            if isinstance(choice, dict):
                refusal = self.server.owner_refusal(choice.pop("submit_code", None))
                if refusal is not None:  # before the choice is read: nothing of it is looked at or answered
                    return self._error(403, refusal)
                reason = choice.pop("scope_reason", None)  # beside the choice, as beside a page's selection
            selection = _owner_selection(controller, choice)
        except (ValueError, UnicodeError) as error:
            return self._send(400, {"error": "Invalid submission", "detail": _reason(error)})
        # The request key is the owner's alone: it is made with the control token, which no page
        # shows. One made of the review's id and the selection could be computed by a visitor of a
        # public page and sent first, with another selection, to have the owner's refused.
        key = "owner-" + _digest({"token": self.server.control_token, "selection": selection})
        sent = {**selection, "operation_contract_digest": controller.operation_contract_digest,
                **({} if reason is None else {"scope_reason": reason})}
        if gateway is None:
            return self._send(*self._perform(None, lambda: dict(sent), key, owner=True))

        def upstream(path, selection=None, gateway_key=None):
            # What the gateway asks of this service. The record of a job it already knows is read its
            # own way; the submission is answered here, with the refusal's private reason.
            if selection is None:
                return gateway.upstream(path)
            return self._perform(None, lambda: dict(selection), gateway_key, owner=True)
        try:
            code, answer = gateway.submit(sent, key, OWNER_SESSION, upstream=upstream)
        except (OSError, ValueError, http.client.HTTPException) as error:
            traceback.print_exc()
            return self._send(503, {"error": "The execution service is unavailable; retry this same selection",
                                    "detail": _reason(error)})
        return self._send(code, answer)


def _reason(error):
    """A refusal's own words, for the owner's control channel only (they may name private paths)."""
    text = str(error)
    return text if isinstance(error, ValueError) and text else (type(error).__name__ + ": " + text).rstrip(": ")


def _same_selection(saved, selection):
    """Whether ``saved``, the selection the controller kept with a job (sorted lists, the percentage
    a float), is ``selection`` as a page or the owner submits it. One the
    planner would refuse (a percentage that is no number, a name that is no string) is no job's."""
    percent, names = selection["retain_percent"], (selection["locked"], selection["excluded"])
    if (not isinstance(saved, dict) or type(percent) not in (int, float)
            or any(not isinstance(name, str) for group in names for name in group)):
        return False
    return (saved.get("manifest_sha256") == selection["manifest_sha256"] and saved.get("retain_percent") == percent
            and saved.get("locked") == sorted(names[0]) and saved.get("excluded") == sorted(names[1]))


def _owner_selection(controller, choice):
    """The selection the review's page would send for the owner's ``choice`` of scope and size target.

    It starts from the review's own selection, as its page shows it when it opens, or with
    ``scope_preset`` ("core" or "all") from that preset, as the page's preset buttons choose it and
    as plan_capabilities reads it: either leaves out what the manifest lists as not in this edition
    (capabilities.scope_preset_choices), unless a pin selects it. ``locked`` and ``excluded`` are
    then the owner's single choices on
    top of that, as on the page: a pin stays with what it depends on, so whatever the start left
    out of those is selected again, and an exclusion is added to the start's. Neither replaces the
    start, and an empty list is a list not given: nobody sees this selection on a page before its
    job runs, so it is never wider than the reviewed one unless the choice says so (a pin, or the
    preset "all"). ``retain_percent`` is the review's unless given. The lists are sorted and the percentage is a float,
    so one selection has one key. The planner checks the capabilities themselves when the
    selection is submitted.

    The pins the review was started with (its plan's ``locked``: what a scope check's closing or a
    trial made the host keep) are part of the review's own selection and of no preset. A choice
    that names a preset and neither ``locked`` nor an exclusion keeps them on that preset: for
    the review's own preset that is the selection its receipt showed. Before, such a choice
    dropped them without a word, and the one call an unattended host is told to make is that
    choice: its job started without what the trial had made it keep and failed at its freeze. A
    choice that names a preset with a ``locked`` of its own (an empty list too: that is how no
    pin is said) or with an exclusion decides for itself, and the review's pins are not added."""
    from .capabilities import _strings, scope_preset_choices

    if not isinstance(choice, dict) or set(choice) - set(OWNER_CHOICE):
        raise ValueError("A submission names only " + ", ".join(OWNER_CHOICE))
    plan = controller._plan  # the reviewed plan itself: read, never changed
    preset, locked, excluded, retain = (choice.get(name) for name in OWNER_CHOICE)
    own = locked is not None  # a list of the choice's own, an empty one too
    locked = [] if locked is None else _strings(locked, "locked")
    excluded = set([] if excluded is None else _strings(excluded, "excluded"))
    if preset is not None:
        if not own and not excluded:
            locked = list(plan["locked"])  # the preset alone: with the pins the review was started with
        excluded |= set(scope_preset_choices(plan["manifest"], preset, locked)["excluded"])
    else:
        kept_out = set(plan["excluded"])
        if locked:
            # Outside the core with these pins is outside every pin's dependencies: only that much of
            # what the review left out stays out (the review left nothing of the core out).
            kept_out &= set(scope_preset_choices(plan["manifest"], "core", locked)["excluded"])
        locked, excluded = set(plan["locked"]) | set(locked), excluded | kept_out
    retain = plan["retain_percent"] if retain is None else retain
    if type(retain) not in (int, float) or not math.isfinite(retain) or not 0 < retain <= 100:
        raise ValueError("retain_percent must be a number above 0 and at most 100")
    return {"schema_version": 3, "manifest_sha256": plan["manifest_sha256"], "retain_percent": float(retain),
            "locked": sorted(locked), "excluded": sorted(excluded)}


def owner_profiles(record):
    """The profiles a review's jobs carry, by its record (owner.json): the review's own
    (``owner_profile``) and those of the review made again with capabilities its owner kept as the
    original's on its page (``kept_profiles``: ReviewServer.keeping). A job is the review's when
    its configuration names one of them; a record that lists none has the one."""
    more = record.get("kept_profiles")
    return {record["owner_profile"], *(name for name in more if isinstance(name, str))} if isinstance(more, list) \
        else {record["owner_profile"]}


def _taken_elsewhere(controller, job_id):
    """What the status of the controller's job says of the other code its owner took it onto
    (execution.other_code, with ``since``); None for every other job, and where the job cannot be read."""
    # (The job may be one of this review made again with capabilities its owner kept: ExecutionController.keeping.)
    said, kept = None, getattr(controller, "_kept", None)
    for owner in (controller, *(kept.values() if isinstance(kept, dict) else ())):
        try:
            said = other_code(owner._job(job_id)[1])
            break
        except (OSError, ValueError, KeyError):
            continue
    return said if said and "since" in said else None


def _control_refusal(error, adopted=False):
    """Public text for a refused job action; private detail stays in the job's own records.
    ``adopted``: the job's owner took it onto other nanolize code (_taken_elsewhere), which a
    refusal for the code says in place of the offer of a new run."""
    if isinstance(error, AwaitingAnswer):
        return "This job waits for the owner to answer the controller's question; answer it (nanolize job-answer), then resume"
    if isinstance(error, OwnerStopped):
        return "The owner stopped this job; only the owner can resume it"
    if isinstance(error, FreezeInterrupted):
        return FREEZE_INTERRUPTED  # the job's own state, which its record says too
    if isinstance(error, ResumeUnavailable):
        return "This job's outcome is final and it cannot be resumed; start a new run"
    if isinstance(error, CheckpointInvalid):
        return "Resume refused: the saved checkpoint can no longer be continued; the job status explains why"
    if isinstance(error, TokenBudgetExceeded):
        return ("The job's token limit is spent; its owner can resume it with more tokens (nanolize job-resume "
                "--add-tokens N, or extra_tokens). The job's last event says what else it can do")
    if isinstance(error, JobBudgetExceeded):
        return ("The job time budget is exhausted; its owner can resume it with more time (nanolize job-resume "
                "--add-seconds N, or extra_seconds). The job's last event says what else it can do")
    if isinstance(error, RuntimeMismatch):
        if adopted:
            # The same job, which its owner continues elsewhere: nothing to start anew, and no way back offered.
            return ("This job's owner took it onto another nanolize version, where it goes on: it is followed from "
                    "here and resumed from a session on that version")
        return ("This job belongs to another nanolize version; resume it from a session on that version, or start "
                "a new run. Its owner can take it onto this version where both run by one operation contract "
                "(nanolize job-resume --adopt-runtime)")
    if isinstance(error, SourceVersionChanged):
        return "The reviewed source checkout changed; restore it before resuming this job"
    return "This job action is not available in the job's current state; reload its status"


def _directory(state_root, review_id):
    if not isinstance(review_id, str) or not REVIEW_ID.fullmatch(review_id):
        raise ValueError("review_id must be a 32-character review identifier")
    return Path(state_root).expanduser().resolve() / "reviews" / review_id


def _safe_receipt(value, page_key=None):
    """What a review's receipt says to its caller. For a review whose page is served on loopback,
    ``url`` is the link a person opens: the page's address with its key (``page_key``), without
    which the page is not served. A public review's ``url`` is its public page."""
    shown = {key: value[key] for key in ("review_id", "status", "url", "api_only", "state_root",
        "public", "provider", "expires_at", "lifetime", "public_max_jobs", "unattended", "error") if key in value}
    if page_key and not value.get("api_only") and LOCAL_URL.match(str(shown.get("url", ""))):
        shown["url"] += "/?key=" + page_key
    return shown


def _page_key(directory):
    """The key of a review's local page, from its private state; None for a review that has none
    (one an older nanolize started, whose page needs none)."""
    try:
        key = read_json(directory / "control.json").get("page_key")
    except (OSError, ValueError, AttributeError):
        return None
    return key if isinstance(key, str) and key else None


# How long the start of a review waits for its service to answer (start_execution_review). The service makes
# its controller anew in its own process, which plans the repository once more. Thirty seconds (120 where it
# also opens a public page) were enough for that until a repository of a million lines, whose plan takes 85:
# its review could not be started by the tool at all. So the wait is what it was, and STARTUP_FACTOR times
# what the same planning just took in this process where that is more. It is a bound and no pause: a service
# that answers is served at once, one whose process ended is seen at once, and a start that hangs ends when
# the wait is up, with the error it always had.
STARTUP_SECONDS, PUBLIC_STARTUP_SECONDS, STARTUP_FACTOR = 30, 120, 5


def _startup_seconds(planned, public):
    """The seconds the start of a review waits for its service, where making the review's controller
    took ``planned`` seconds in this process."""
    return max(PUBLIC_STARTUP_SECONDS if public else STARTUP_SECONDS, STARTUP_FACTOR * planned)


def start_execution_review(path, manifest_path, state_root, base_ref="HEAD", runner_argv=None,
                           prepare_checks=None, candidate_checks=None, publish_remote=None,
                           allow_execution=False, api_only=False, auth_token=None, port=0,
                           max_attempts=None, job_timeout=None, runner_timeout=None, execution_backend=None,
                           installation_checks=None, installation_python=None,
                           mode="rewrite", retain_percent=50, report_repository=None,
                           report_branch="gh-pages", public=False, public_origin=None,
                           cloudflared=None, public_max_jobs=1, public_port=0,
                           max_optimization_attempts=DEFAULT_MAX_OPTIMIZATION_ATTEMPTS, scope_preset="core",
                           check_validation=None,
                           strategy="controller", controller_policy=None, locked=None,
                           check_executor=None, known_unstable_checks=None, max_total_tokens=None, carry=None,
                           original_overlap=None, runner_trial=False, unattended=False, on_submit_code=None,
                           original_replay=None, performance=None,
                           pair=None, max_behavior_repairs=DEFAULT_MAX_BEHAVIOR_REPAIRS, scope_check=None):
    """Start a detached, owner-configured review without starting a nanolize job.

    The review's page is served on loopback unless ``public`` asks for a public one. The receipt's
    ``url`` is the link a person opens; for a local page it carries the page's key, without which
    the service serves nothing (ReviewHandler._page).

    A job starts when a person presses Submit on the page. Submitting without the page
    (submit_execution_review) needs the review's submit code, which is made here and never kept:
    the review's state holds a salted digest of it. ``on_submit_code`` is called with it once the
    review is ready (the review command prints it on a terminal). The receipt carries it, as
    ``submit_code``, only for a review its owner starts for a run nobody attends (``unattended``),
    and the review's record then says ``unattended``: who starts such a review lets whoever reads
    the receipt start its job.

    ``runner_trial``: each job of the review tries its runners with one small call as its first
    step (runner_trial.at_job_start). Off unless asked for here; the review command and the MCP
    tool ask for it by default.

    ``pair``: "on" or "off" where the owner says whether a submission is two jobs (nanolize.pair);
    None: one job, as "off".

    ``locked``: capabilities the review opens with beside what ``scope_preset`` selects (the list a
    scope check's ``closing`` or a trial's ``scope`` gave its host). The selection the review shows,
    the scope check and the readiness audit of its receipt and a submission that names no selection
    are then of the preset with those, as the plan the host made with the same list.

    ``max_behavior_repairs``: how many behavior and delivery repairs each job may spend before repair
    stops and the best candidate is delivered with what it still fails (None: no limit).

    ``scope_check``: "report" or "block" makes the scope check (scope_check.check_scope) part of
    this review; None, as from the command line and from every caller that does not ask, makes
    none and no submission is ever refused for it. With it, the check of the default selection is
    made now, with the structure index of this state root's store when one is current, and with
    the job readiness audit as a submission makes it for the main job and for the draft job of a
    pair: the receipt carries it (``scope_check``), the review's state keeps it whole, and the
    page says its counts. Each submission then makes the check of its own selection and keeps it
    with its job; under "block" a selection whose kept files use files of removed capabilities,
    or whose manifest could be bound to the index and is not, is refused unless the submission
    carries a written reason (``scope_reason``). The review starts whatever the check says, and
    also when the check cannot be made."""
    _require_execution(allow_execution)
    audit = None
    if type(unattended) is not bool:
        raise ValueError("unattended must be a boolean")
    if scope_check is not None:
        from . import scope_check as scope
        scope.enforcement(scope_check)
    # The service rebuilds its controller from exactly these options.
    options = dict(base_ref=base_ref, runner_argv=runner_argv, prepare_checks=prepare_checks,
        candidate_checks=candidate_checks, installation_checks=installation_checks,
        installation_python=installation_python, mode=mode, retain_percent=retain_percent,
        scope_preset=scope_preset, locked=locked, report_repository=report_repository, report_branch=report_branch,
        publish_remote=publish_remote, max_attempts=max_attempts,
        max_optimization_attempts=max_optimization_attempts, job_timeout=job_timeout,
        runner_timeout=runner_timeout, execution_backend=execution_backend,
        check_validation=check_validation, strategy=strategy, controller_policy=controller_policy,
        check_executor=check_executor,
        known_unstable_checks=known_unstable_checks, max_total_tokens=max_total_tokens, carry=carry,
        original_overlap=original_overlap, runner_trial=runner_trial, original_replay=original_replay,
        performance=performance,
        pair=pair, max_behavior_repairs=max_behavior_repairs)
    # Validate before spawning; nothing runs against the target project here.
    began = time.monotonic()
    controller = ExecutionController(path, manifest_path, Path(state_root) / "jobs",
                                     allow_execution=allow_execution, **options)
    planned = time.monotonic() - began  # what the service needs once more before it answers (_startup_seconds)
    if api_only and (not isinstance(auth_token, str) or len(auth_token) < 32):
        raise ValueError("API-only mode requires a private bearer token of at least 32 characters")
    if type(port) is not int or not 0 <= port <= 65535:
        raise ValueError("port must be between 0 and 65535")
    if type(public) is not bool:
        raise ValueError("public must be a boolean")
    if not public and (public_origin is not None or cloudflared is not None or public_port):
        # A review was public unless told otherwise: a call written for that default is told so,
        # not given a local page in silence.
        raise ValueError("public_origin, public_port and cloudflared configure a public review, which a review is "
                         "only when asked: pass public=True (--public), or leave them out for a local page")
    if public and api_only:
        # Nor is a review asked to be public made a private API in silence: an API-only review serves no
        # page and stays private.
        raise ValueError("A public review publishes its Submit page, and an api_only review serves no page and stays "
                         "private: pass one of public=True (--public) and api_only (--api-only)")
    if installation_python is not None and shutil.which(installation_python) is None:
        # Looked for now, as a job's runner is before the job starts: a job would find it missing only
        # at its first candidate's installation check.
        raise ValueError("installation_python names no interpreter that can be run here: " + str(installation_python))
    if public:
        # The controller already rejects unreviewed imported graphs. A public
        # page must also have explicit contracts before presenting live Submit.
        if not controller.plan["manifest"].get("checks"):
            raise ValueError("Public Submit requires explicit verification checks; finalize the capability mapping and check contracts before starting the review")
        from .execution_readiness import require_execution_readiness
        try:
            from .leaf_test_validity import exempted
            audit = require_execution_readiness(controller.root, controller.plan, require_behavior_checks=True,
                                                exempted=exempted(controller._config.get("check_validation")),
                                                policy=controller._config.get("check_validation"))
        except ValueError as error:
            # The owner started this review: what a job would fail on for certain is said with its check and files.
            raise ValueError("Public Submit is not ready for the default selection. Finalize direct check mappings for every selected source leaf and usable behavior contracts before publishing. " + str(error)
                             + "".join(". " + detail for detail in getattr(error, "details", ()))) from error
        from .public_review import validate_public_options
        public_origin, cloudflared = validate_public_options(origin=public_origin,
            cloudflared=cloudflared, max_jobs=public_max_jobs, port=public_port)
    # An owner who asked for compute nodes learns now whether a job's worker can reach the scheduler.
    from . import check_executor, execution
    check_executor.preflight(controller._config.get("check_executor"), [Path(state_root).expanduser().resolve() / "jobs",
                                                                         Path(controller.root)],
                             execution._worker_environment(settings=controller._config.get("check_executor")))
    # Before anything is kept or started: without file locks every job would fail. In the repository's
    # Git directory, where its jobs take turns on one lock (the worker's; nothing answers a browser
    # for it), and in the state root, where each job is registered and controlled.
    require_file_locks(Path(controller._config["active_lock"]).parent)
    require_file_locks(Path(state_root).expanduser().resolve())
    # What the audit of the default selection tells and does not block on: the receipt names it to the
    # owner, and the page says how many checks there are (_review_plan).
    notes = _check_notes(controller) if audit is None else audit["notes"]
    # Told beside them, and as little a refusal: an interpreter of the checks that resolves, through its links,
    # to a file no compute node may see, where this review's checks go to a node (interpreter_notes).
    unseen = check_executor.interpreter_notes(
        controller._config, [Path(state_root).expanduser().resolve() / "jobs", Path(controller.root)],
        execution._worker_environment(settings=controller._config.get("check_executor")))
    # What a Submit of that selection is refused for as this review is configured (the test design or the
    # performance measurement lacks a runner or a command, or nothing could verify the selection): said now, in
    # the receipt, so that its owner starts the review again with the setting before anybody submits.
    settings = execution.submission_refusals(controller._config, controller._plan, controller.root)
    # With them, for the readiness class of the scope check (which says that a Submit is refused whatever the
    # audit holds): the files of the original whose size cannot be measured, the first thing a Submit says.
    refusals = _known_refusals(controller, settings)
    # What refuses no Submit and decides what a job of this review can end as: said now, beside the refusals, so
    # that nobody learns it from a result (no installation check configured: execution.no_installation_said).
    warnings = [] if controller._config.get("installation_checks") else [execution.no_installation_said()]
    # What the latest trial of this commit found before the review (check_trial), as its record in this state
    # says it: for the owner to read before Submit, and for the run's last report. Read now: what it found of
    # the checks' inputs in the tree its recipes prepared is said by the readiness class below, and here.
    from .check_trial import latest
    tried = latest(Path(state_root).expanduser().resolve() / "jobs", controller.root, controller.plan["git_head"],
                   controller.plan.get("manifest_sha256"))
    warnings += _trial_warnings(tried)
    # What is known now to refuse the export of the verification bundle a job makes at its seal.
    unexportable = _bundle_notes(controller)
    # What else of the original could be kept as it is (keep_rule.candidates, by the inputs the preparation
    # recipes declare): read once, now, so that the owner sees it before the Submit, with the text to type,
    # also where no carry= was written. The page gets the same list. A tree that cannot be read, or not within
    # the rule's time, gives no list and the reason: the review starts all the same.
    from . import keep_rule
    could_keep, not_listed = keep_rule.candidates(controller.plan, keep_rule.recipe_inputs(controller._config))
    checked = None
    if scope_check is not None:
        # The scope check of the default selection, and what each submission of this review checks with.
        checked, index = _scope_checked(controller, state_root, refusals, tried)
        options["scope_check"] = {"mode": scope_check, "index": index}
        # And what the check and its readiness audit refuse a Submit for: the receipt's list holds every
        # refusal that is known now, in the order a Submit says them.
        refusals = _known_refusals(controller, settings, checked, scope_check)
    review_id = uuid.uuid4().hex
    directory = _directory(state_root, review_id)
    directory.mkdir(mode=0o700, parents=True)
    # What a job's sessions are kept from has to be there before one starts: a sandbox closes what is there
    # then, and a directory that is made afterwards, below one the session may read, is open to it
    # (codex_boundary). The jobs', the reviews' and the run pages' directories are there by now. The one of
    # the plans' scope reports is made by the first plan that names this state, which may come later.
    try:
        (directory.parent.parent / PLAN_REPORTS).mkdir(mode=0o700, exist_ok=True)
    except OSError:
        pass  # something else stands there: no report can be written there either
    control, page_key = secrets.token_urlsafe(48), secrets.token_urlsafe(32)
    submit_code, submit = new_submit_code()
    # As this review configured them: the service's jobs carry this review's owner profile (owner.json). The
    # check executor's workers that parallel mode widens to this machine's CPU quota are not read again there.
    options.update(base_ref=controller.plan["git_head"], check_executor=controller._config["check_executor"])
    config = {"path": str(controller.root), "manifest": controller.plan["manifest"],
        "state_root": str(Path(state_root).expanduser().resolve()), "controller": options,
        "api_only": bool(api_only), "port": port, "review_id": review_id,
        "auth_token": auth_token, "control_token": control, "page_key": page_key, "submit": submit,
        "unattended": unattended, "public": public, "public_origin": public_origin, "cloudflared": cloudflared,
        "public_max_jobs": public_max_jobs, "public_port": public_port,
        # A note names a check, or it is of the selection itself (the audit's design_not_available): the page
        # counts the checks and has a line for each kind of the others (_review_plan).
        "noted_checks": len({item["check"] for item in notes if "check" in item}),
        "noted_selection": sorted({item["code"] for item in notes if "check" not in item}),
        **({"carry_candidates": could_keep} if could_keep else {}),
        # In counts, for the page (_review_plan): one line among its notes, and the classes with their counts
        # and the switch for its section on the check. The findings are the receipt's and the review's own
        # record, which the review's page on its owner's machine is told of (ReviewServer.structure).
        **({"scope_note": scope.summary(checked), "scope_public": {"mode": scope_check, **scope.public(checked)}}
           if checked is not None else {})}
    payload = json.dumps(config, allow_nan=False).encode() + b"\n"
    if len(payload) > MAX_CONFIG_BYTES:
        raise ValueError("Review startup configuration exceeds the 32 MiB limit")
    write_json(directory / "control.json", {"token": control, "page_key": page_key, "submit": submit})
    if checked is not None:
        write_json(directory / scope.JOB_RECORD, {"mode": scope_check, "report": checked})
    # ``root``: the repository the review was started on, for whoever asks later whether a review still needs
    # it (the removal of an input worktree: input_branch.users).
    write_json(directory / "owner.json", {"owner_profile": controller._profile,
                                    "execution_state_root": str(controller.state_root),
                                    "root": str(controller.root)})
    with (directory / "service.log").open("ab", buffering=0) as log:
        os.chmod(directory / "service.log", 0o600)
        environment = detached_environment()
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parent.parent)
        child = subprocess.Popen([sys.executable, "-m", "nanolize.execution_server", "--worker"],
            stdin=subprocess.PIPE, stdout=log, stderr=log, start_new_session=True, env=environment)
        try:
            child.stdin.write(payload)
            child.stdin.close()
        except BaseException:
            child.terminate()
            child.wait(timeout=5)
            raise
    _CHILDREN[review_id] = child
    # ``machine``: whose process table the id is of, for a reader on another machine of a shared file system
    # (the removal of an input worktree asks whether this review still runs: input_branch._needing).
    from .execution_backends import machine
    write_json(directory / "process.json", {"pid": child.pid, "status": "starting", "machine": machine()})
    deadline = time.monotonic() + _startup_seconds(planned, public)
    while time.monotonic() < deadline:
        receipt = directory / "receipt.json"
        if receipt.exists():
            result = read_json(receipt)
            if result["status"] == "ready":
                # Said to the caller beside the receipt when the manifest declares no external contract, or
                # leaves of it state theirs in words only (graph_contract.notice). The review has started
                # all the same; its saved receipt and its status do not carry it.
                from .graph_contract import notice
                note = notice(controller._plan)
                if on_submit_code is not None:
                    on_submit_code(submit_code)
                # Said the same way: what the readiness audit of the default selection tells the owner and
                # blocks nothing (_check_notes), in the audit's words, which name the check and the files.
                told = [item["detail"] for item in [*notes, *unseen]]
                # (What the latest trial of this commit found before the review was read above: ``tried``.)
                # And what the snapshot of the original noted and did not refuse the review for, by file.
                noted = list(controller.inventory_notes)
                # Where the review runs from the run's input branch: the branch, its worktree, and the files that
                # were committed there beyond what the user had checked out (input_branch.describe), so that the
                # run's last report can say where the added test files are.
                from .input_branch import describe
                opened = describe(controller.root)
                # What the manifest carries and why (capabilities.carried_report), with the owner's notes: the
                # capabilities carried for want of a valid test are named apart from those carried by choice.
                from .capabilities import carried_report, dropped_report, listed_but_selected
                kept_as_is = carried_report(controller.plan, notes=True, root=controller.root)
                # And what the host left out before the review because it cannot be verified here
                # (capabilities.dropped_report): apart from what the user deselects.
                left_out = dropped_report(controller.plan, notes=True)
                # And the capabilities the manifest lists so that the selection this review opens with keeps all
                # the same (a required capability needs them): listed as not in this edition but selected.
                still_selected = listed_but_selected(controller.plan)
                # How each performance claim will be measured in the selection this review opens with, or why not.
                from .performance_claims import review_ways
                measured_how = review_ways(controller._config, controller.plan)
                return {**_safe_receipt(result, page_key), **({"notice": note} if note else {}),
                        **({"performance_claims": measured_how} if measured_how else {}),
                        **({"check_notes": told} if told else {}),
                        **({"inventory_notes": noted} if noted else {}),
                        **({"carried": kept_as_is} if kept_as_is else {}),
                        # What else could be kept, each group with the paths to give under carry=; where the
                        # rule gave no answer, an empty list and why (keep_rule.TIME_LIMIT, NOT_READ).
                        **({"carry_candidates": could_keep} if could_keep or not_listed else {}),
                        **({"carry_candidates_unavailable": not_listed} if not_listed else {}),
                        **({"dropped": left_out} if left_out else {}),
                        **({"dropped_but_selected": still_selected} if still_selected else {}),
                        **({"trial": tried} if tried else {}),
                        **({"input_branch": opened} if opened else {}),
                        # Said the same way: why a Submit of this review is refused as it is configured.
                        **({"submit_refusals": refusals} if refusals else {}),
                        # And what a Submit is not refused for although it settles how a job can end.
                        **({"submit_warnings": warnings} if warnings else {}),
                        # And why a job of this review will not export its verification bundle, by field.
                        **({"bundle_notes": unexportable} if unexportable else {}),
                        # The scope check of the default selection, as an answer carries it, and the switch.
                        **({"scope_check": {"mode": scope_check, **scope.receipt(checked, directory / scope.JOB_RECORD)}}
                           if checked is not None else {}),
                        **({"submit_code": submit_code} if unattended else {})}
            if result["status"] == "failed":
                raise OSError(result.get("error", "Public review failed to start"))
        if child.poll() is not None:
            raise OSError("Review service failed to start; inspect its private service.log")
        time.sleep(0.05)
    child.terminate()
    try:
        child.wait(timeout=10)
    except subprocess.TimeoutExpired:
        child.kill()
        child.wait(timeout=3)
    raise OSError("Review service startup timed out")


def _channel(directory):
    """A review service's private control channel, from the review's own records: its receipt, its
    control token and its loopback address."""
    receipt = read_json(directory / "receipt.json")
    token = read_json(directory / "control.json")["token"]
    # The local receipt is trusted state, but never use it as an arbitrary URL.
    local_url = receipt.get("local_url", receipt.get("url", ""))
    if not re.fullmatch(r"http://127\.0\.0\.1:[0-9]{1,5}", local_url):
        raise ValueError("Invalid local review receipt")
    return receipt, token, local_url


def _control(state_root, review_id, stop=False):
    directory = _directory(state_root, review_id)
    receipt, token, local_url = _channel(directory)
    request = Request(local_url + ("/_control/stop" if stop else "/_control/status"),
        data=b"" if stop else None, headers={"Authorization": "Bearer " + token})
    already_stopped = False
    try:
        with _LOOPBACK.open(request, timeout=3) as response:
            state = json.load(response)
        receipt["status"] = state["status"]
    except (URLError, OSError):
        # A service records "stopped" itself, as it ends (its job needed nothing more, or an earlier
        # stop): asked to stop again, nothing answers because nothing is left to stop. Any other
        # record of a service nothing answers for is no proof that it stopped.
        already_stopped = stop and receipt["status"] == "stopped"
        if not already_stopped and (receipt["status"] not in {"failed", "stopped"} or not receipt.get("public")):
            receipt["status"] = "unavailable"
    if stop and receipt["status"] == "stopped":
        write_json(directory / "receipt.json", receipt)
        child = _CHILDREN.pop(review_id, None)
        if child:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    return {**_safe_receipt(receipt, _page_key(directory)), **({"already_stopped": True} if already_stopped else {})}


def execution_review_status(state_root, review_id):
    """Inspect the private local service control channel; no job is started."""
    return _control(state_root, review_id)


def stop_execution_review(state_root, review_id):
    """Stop accepting jobs; independently running jobs continue to completion.

    A service that already stopped and recorded it is "stopped" (``already_stopped``); one that
    its records call alive and nothing answers for is "unavailable", and one that answers without
    stopping keeps the status it reports."""
    return _control(state_root, review_id, stop=True)


def submit_execution_review(state_root, review_id, scope_preset=None, locked=None, excluded=None,
                            retain_percent=None, allow_execution=False, submit_code=None, scope_reason=None):
    """Submit a prepared review without its page: the running review service starts its job.

    For a run its owner asked to go unattended; otherwise a person confirms the scope on the page
    and presses Submit & start. ``submit_code`` is the code the review gave when it started (on
    the terminal of the review command; in the receipt of a review started as ``unattended``):
    without it nothing is sent, and the service refuses a wrong one (after CODE_ATTEMPTS wrong
    codes, every further submission without the page). The choice (_owner_selection) goes to the
    service that start_execution_review started, over its private control channel, and from
    there the way the page's Submit goes (ReviewHandler._owner_submit): the service holds the
    review's only controller, its job quota and its request keys, so there is one place a job
    starts. A selection the review already has a job for returns that job, whether the page or
    an earlier submission started it. Returns the job's public record, as the page's Submit
    receives it; a refusal is raised with the reason.

    ``scope_reason``: for a review whose scope check blocks (start_execution_review's
    ``scope_check``), the written reason why a selection the check refuses should start as it is.
    The refusal names what the check holds against the selection; a submission that carries the
    reason starts its job, and the reason is kept with the job."""
    _require_execution(allow_execution)
    if not isinstance(submit_code, str) or not submit_code.strip():
        raise PermissionError("Submitting a review without its page requires its submit code (submit_code): the "
                              "review gave it when it started, on the terminal of nanolize review or, for a review "
                              "started for an unattended run, in its receipt. Nothing was submitted")
    receipt, token, local_url = _channel(_directory(state_root, review_id))
    if not isinstance(read_json(_directory(state_root, review_id) / "control.json").get("submit"), dict):
        raise OSError("This review has no submit code: it was started by an older nanolize. Nothing was "
                      "submitted; start the review again")
    choice = {name: value for name, value in zip(OWNER_CHOICE, (scope_preset, locked, excluded, retain_percent))
              if value is not None}
    choice["submit_code"] = submit_code
    if scope_reason is not None:
        from .scope_check import written_reason
        choice["scope_reason"] = written_reason(scope_reason)  # refused here when it says nothing: nothing is sent
    request = Request(local_url + "/_control/submit", data=json.dumps(choice, allow_nan=False).encode(),
                      headers={"Authorization": "Bearer " + token, "Content-Type": "application/json"})

    def answer(response):
        try:
            value = _json(response.read())
        except ValueError:
            return {}
        return value if isinstance(value, dict) else {}

    try:
        with _LOOPBACK.open(request, timeout=SUBMIT_SECONDS) as response:
            record = answer(response)
    except HTTPError as error:
        with error:
            refusal = answer(error)
        said = refusal.get("detail") or refusal.get("error") or "HTTP " + str(error.code)
        if error.code == 401:  # the review's service is gone and another answers at its address
            raise OSError("The service at this review's address does not accept its control token: the review "
                          "has stopped. Nothing was submitted; start a new review") from None
        if error.code == 404 and refusal.get("error") == "Route not found":  # a service without this route
            raise OSError("This review's service does not take an owner's submission: it was started by an "
                          "older nanolize. Nothing was submitted; start the review again") from None
        if error.code == 403:
            raise PermissionError("The review refused this submission: " + said) from None
        if error.code < 500:
            raise ValueError("The review refused this submission: " + said) from None
        raise OSError("The review service could not accept this submission: " + said
                      + ". Its private service.log may say more") from None
    except URLError as error:  # the request did not reach a service
        raise OSError("The review service does not answer (its last recorded status is "
                      + str(receipt.get("status")) + "): nothing was submitted. A review takes submissions "
                      "while its service runs; start a new review if this one has stopped") from error
    except (OSError, http.client.HTTPException) as error:  # sent, and no whole answer came back
        raise OSError("The review service did not answer this submission (" + (_reason(error) or "no answer")
                      + "); it may have been accepted. Submit the same selection again: it returns "
                      "the job if one was started") from error
    if not JOB_ID.fullmatch(str(record.get("job_id", ""))):
        raise OSError("The review service answered without a job; review-status reads the service's state")
    return record


def _job_controller(state_root, review_id, job_id, allow_execution=False):
    owner = read_json(_directory(state_root, review_id) / "owner.json")
    expected_state = Path(state_root).expanduser().resolve() / "jobs"
    if Path(owner["execution_state_root"]).resolve() != expected_state:
        raise ValueError("Review state ownership changed")
    controller = ExecutionController.from_saved(expected_state, job_id, allow_execution=allow_execution)
    if controller._profile not in owner_profiles(owner):
        raise ValueError("Job belongs to another review owner")
    return controller


def execution_job_status(state_root, review_id, job_id):
    """Read a saved job independently of the review service lifetime."""
    return _job_controller(state_root, review_id, job_id).status(job_id)


def cancel_execution_job(state_root, review_id, job_id, allow_execution=False):
    _require_execution(allow_execution)
    return _job_controller(state_root, review_id, job_id, True).cancel(job_id)


def resume_execution_job(state_root, review_id, job_id, allow_execution=False, extra_seconds=None,
                         extra_tokens=None, deliver=False, checks_local=False, exclude_unrunnable=False,
                         adopt_runtime=False):
    """Resume an owned job; ``extra_seconds`` and ``extra_tokens`` first add to its budget,
    ``deliver`` lets a job that waits for more deliver the best candidate it has instead, and
    ``checks_local`` moves the checks of a job whose compute node cannot be used to this machine,
    and ``exclude_unrunnable`` runs a job without the checks it cannot execute here.
    ``adopt_runtime`` takes a job that other nanolize code created onto this code, where both run
    by one operation contract (ExecutionController.resume). The MCP tool of the same name does not
    take it: a parameter there is part of the operation contract, and the code that had it could
    adopt no job made before it. The owner's command does (nanolize job-resume --adopt-runtime)."""
    _require_execution(allow_execution)
    controller = _job_controller(state_root, review_id, job_id, True)
    try:
        return controller.resume(
            job_id, extra_seconds=extra_seconds, extra_tokens=extra_tokens, deliver=deliver, checks_local=checks_local,
            exclude_unrunnable=exclude_unrunnable, adopt_runtime=adopt_runtime)
    except RuntimeMismatch:
        # A job its owner took onto other code is the same job, followed from here: its refusal says that
        # (other_code's note), and not what the refusal of a job of unknown other code offers, a new run.
        elsewhere = None if adopt_runtime else _taken_elsewhere(controller, job_id)
        if elsewhere is None:
            raise
        raise RuntimeMismatch(elsewhere["note"]) from None


def cleanup_execution_job(state_root, review_id, job_id, allow_execution=False):
    _require_execution(allow_execution)
    return _job_controller(state_root, review_id, job_id, True).cleanup(job_id)


def mark_unstable_checks(state_root, review_id, job_id, checks):
    """The owner declares checks of a job unstable (see ExecutionController.mark_unstable)."""
    return _job_controller(state_root, review_id, job_id).mark_unstable(job_id, checks)


def hold_execution_job(state_root, review_id, job_id):
    """Ask a running job to stop after its current step; it stays resumable (see job_runner.hold). A
    controller job holds between two steps of its freeze too; a fixed job without a checkpoint yet
    holds once its contract is sealed. The answer's ``hold`` says which."""
    return _job_controller(state_root, review_id, job_id).hold(job_id)


def _jobs_done(controller, config, started, server=None):
    """Whether the review service's jobs no longer need it: each has ended (a paused job waits for
    its owner and has not), offers no resume and needs no cleanup. A public review keeps serving
    while its submission quota allows more jobs. Only jobs this service created count (its owner
    profile, created after it started), not earlier reviews' jobs in the shared state root; without
    one it keeps serving. ``server``: the service, whose jobs are also those of its review made
    again with capabilities its owner kept on its page (its ``profiles``, ReviewServer.keeping)."""
    profiles = [controller._profile] if server is None else server.profiles
    try:
        records = []
        for path in (controller.state_root / "jobs").glob("*/public.json"):
            job = read_json(path.with_name("config.json"))
            if (job.get("pair") or {}).get("role") == "draft":
                # A pair is one submission and its job is the main job: the draft job stops with it or is
                # given up by its import, and what that leaves of it (cancelled or failed with a resume
                # offered) is nobody's to resume. It decides nothing here and is no run of the quota.
                continue
            if job.get("owner_profile") in profiles and job.get("created_epoch", 0) >= started - 1:
                records.append((controller if server is None else server.owning(path.parent.name)).status(path.parent.name))
    except (OSError, ValueError, KeyError, RuntimeError):
        return False  # Unreadable for now; check again later.
    if config["public"] and len(records) < config["public_max_jobs"]:
        return False
    return bool(records) and all(record["status"] in ENDED and record.get("resume_available") is not True
                                 and not record.get("cleanup_pending") for record in records)


def _check_notes(controller):
    """What the readiness audit of the review's default selection tells and does not block on (its
    ``notes``: a retained check whose command names a file that no candidate holds). They are read
    from the commands' words (execution_readiness.check_notes): no audit is made for them and
    nothing is fingerprinted, so a review starts as fast as it did without them. A plan of which
    they cannot be read has none here, whatever the reason (Git that does not end in time is no
    OSError): its Submit says why."""
    from .execution_readiness import check_notes
    try:
        return check_notes(controller.root, controller.plan)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return []


def _machine():
    """The machine a review's service runs on, as its process record says it (execution_backends.machine)."""
    from .execution_backends import machine
    return machine()


def _bundle_notes(controller):
    """What is known when a review starts to refuse the export of its jobs' verification bundle
    (verification_bundle.export_refusals: the manifest and the signatures of the production
    files, read by the export's own rules), as sentences that name fields and no value. A job
    exports the bundle when it seals its contract, and until now its owner learned only then
    that it could not. None where the question cannot be asked, whatever the reason: the review
    starts, and the export says it at the seal."""
    from .verification_bundle import export_refusals
    try:
        return export_refusals(controller.root, controller._plan)
    except Exception:
        return []


def _readiness_refusal(issues):
    """What a Submit says of a selection the readiness audit refuses (``issues``: code -> the
    capabilities it names): the codes with their capabilities, and what to do. No path and no check."""
    listed = "; ".join(code + (" (" + ", ".join(sorted(ids)) + ")" if ids else "") for code, ids in sorted(issues.items()))
    # A gap is avoided by another selection. What a job fails on for certain (CERTAIN_FAILURES) is in
    # the manifest's checks, which only the owner corrects.
    certain = sorted(set(issues) & CERTAIN_FAILURES)
    advice = (["Deselect the listed capabilities or ask the owner to add direct checks."]
              if set(issues) - CERTAIN_FAILURES else [])
    if certain:
        advice.append("The owner has to correct the checks that the readiness audit names ("
                      + ", ".join(certain) + "): a job with them fails for certain.")
    return "This selection cannot start: " + listed + ". " + " ".join(advice)


def _known_refusals(controller, settings, checked=None, mode=None):
    """Everything a Submit of the selection a review opens with is known to be refused for when
    the review starts, as the sentences the Submit says, in the order it says them (it raises the
    first): the original's files whose size cannot be measured (code_size.unmeasured_refusal); the
    readiness audit, where the review made it (``checked``: its scope check, whose class
    ``readiness`` holds it) and the main job is refused for it; the scope check, where its switch
    (``mode``) says block and a class that blocks holds; and ``settings``, what the review's
    configuration or the manifest lacks (execution.submission_refusals). Each sentence names its
    way out, and the receipt has the findings where it had them (scope_check).

    Before, the receipt's list held the last kind alone. A host that read it empty paid for the
    review's start, was refused at the Submit for one of the others, and paid for a second start."""
    from . import scope_check
    from .code_size import unmeasured_refusal
    # A plan holds its measurement; what stands in for a plan and holds none has no file to name.
    measured = controller._plan.get("size_measurement")
    found = [unmeasured_refusal(measured) if measured else None]
    if isinstance(checked, dict) and "counts" in checked:
        main = (checked.get("readiness") or {}).get("main") or {}
        advisory = controller._config.get("strategy", {}).get("name") == "controller"
        issues = {}
        from .check_trial import CHANGES_ORIGINAL, INPUTS_REFUSED
        for issue in main.get("issues") or ():
            if issue["code"] in (INPUTS_REFUSED, CHANGES_ORIGINAL):
                continue  # a trial's finding, which no submission's own audit holds: a warning, said beside
            if not advisory or issue["code"] in CERTAIN_FAILURES:
                issues.setdefault(issue["code"], set()).update(issue.get("capabilities") or ())
        if issues:
            found.append(_readiness_refusal(issues) + " (The audit is in this receipt: scope_check.readiness.main.)")
        try:
            scope_check.decide(checked, mode)
        except ScopeBlocked as error:
            found.append(str(error) + ".")
    return [*filter(None, found), *settings]


def _trial_warnings(tried):
    """What a receipt's warnings say of the latest trial ``tried`` (check_trial.latest) where it found what
    ends a job in its first capture: a sentence for the checks whose inputs that capture would refuse in the
    tree the recipes prepared (their number and, of the first five, the check and the capture's own
    sentence), and one for the checks that changed the tree they ran in (the checks, and the first five
    files); [] otherwise. No Submit is refused for either (the audit a submission makes reads the checkout and
    runs nothing), and a job of this selection ends at that capture: said before anybody submits."""
    tried = tried if isinstance(tried, dict) else {}
    unreadable = [entry for entry in (tried.get("prepared_inputs") or {}).get("refused") or [] if isinstance(entry, dict)]
    found = []
    if unreadable:
        found.append(
            "The trial of this commit found " + str(len(unreadable)) + (" check" if len(unreadable) == 1 else " checks")
            + " whose inputs the capture of a job's baseline refuses in the tree the preparation recipes leave ("
            + "; ".join(str(entry.get("check")) + ": " + str(entry.get("detail")) for entry in unreadable[:5])
            + ("; and more" if len(unreadable) > 5 else "") + "). A job of this selection ends at that capture. Correct "
            "those checks in the manifest and start the review again: the trial's record names each "
            "(trial.prepared_inputs), and scope_check.readiness.main lists them where the review was started with "
            "a scope check.")
    changes = tried.get("tree_changes") if isinstance(tried.get("tree_changes"), dict) else {}
    if changes.get("status") == "changed":
        files = [str(entry.get("path")) for entry in changes.get("files") or [] if isinstance(entry, dict)]
        checks = [str(name) for name in changes.get("checks") or []]
        found.append(
            "The trial of this commit found that its checks changed the tree they ran in"
            + (" (" + ", ".join(checks[:5]) + (" and others" if len(checks) > 5 else "") + ")" if checks else "")
            + (": " + ", ".join(files[:5]) + (" and others" if len(files) > 5 else "") if files else "")
            + ". A job binds the original's tree before and after the checks of its baseline capture and ends for such "
            "a change (\"The original's inputs or environment changed during its baseline capture\"). Make those "
            "checks leave the tree as they find it and start the review again: the trial's record names each file "
            "with its checks (trial.tree_changes), and scope_check.readiness.main lists the checks where the "
            "review was started with a scope check.")
    return found


def _scope_checked(controller, state_root, refusals=(), trial=None):
    """The scope check of a review's default selection, made when the review starts (report, the
    path of the structure index it read or None): from the plan, the import table and the index of
    ``state_root``'s store that the check reads for the checkout, with the readiness audits of the
    main job, and of a draft job where a Submit of this review makes one (its owner asked for two
    jobs: pair.SETTING, a controller job), as its class ``readiness``. Never a refusal: a check that cannot
    be made is said in its place, and the review starts. ``refusals``: what a Submit of that
    selection is refused for as the review is configured (execution.submission_refusals), which
    the main job's audit then says (scope_check.readiness). ``trial``: what the latest trial of
    this commit found (check_trial.latest), of which that audit says what ends a job in its first
    capture (scope_check.readiness)."""
    from . import scope_check
    # The reviewed plan itself: read, never changed. The index is looked up with the check's own snapshot.
    report, index = scope_check.located(controller.root, controller._plan, state_root=state_root)
    plan = controller._plan
    policy = controller._config.get("check_validation")
    from . import pair
    controlled = controller._config.get("strategy", {}).get("name") == "controller"
    report = scope_check.with_readiness(report, scope_check.readiness(
        controller.root, plan, policy, advisory=controlled, refusals=refusals,
        draft=controlled and controller._config.get(pair.SETTING) == "on", trial=trial))
    return report, None if index is None else str(index)


def _refused_check(error):
    """The check of a submission the scope check refuses (``error``: ScopeBlocked), as the refusal
    carries it to any reader under ``scope_check``: through the whitelist every other public place
    of the check goes through (public_view._public_scope_check), with the switch that refused. A
    gateway relays the refusal whole to every visitor of a public review, so what a class counts is
    copied by its name and its type here too, and a count or a word the whitelist does not know
    stays with the service. A check the whitelist refuses is left out: the refusal stands by its
    code and its sentence, and the page then asks for the reason without the counts."""
    try:
        return {"scope_check": _public_scope_check({**error.public, "mode": "block"})}
    except (ValueError, TypeError, KeyError, AttributeError):
        return {}


# What the page says of a note of the readiness audit that names no check, by the note's code: of the selection
# the review opens with, in a line without a name, like every line of the page. The receipt has the audit's words.
_SELECTION_NOTES = {
    "design_not_available": "No test is designed for the selection this review opens with, or for some of its "
                            "capabilities, or none in the language of its source, by the readiness note of that "
                            "selection, which a review that is not public reads without the review's leaf test "
                            "policy. A capability counts by the checks the manifest maps to it, and one that the "
                            "job's freeze finds without a valid test is settled by the policy for code that cannot "
                            "be verified. The receipt of this review says to its owner for which capabilities, and "
                            "why (design_not_available).",
    "build_shell_missing": "The selection this review opens with holds capabilities of C, C++, Rust or Go source that "
                           "the job has no build shell for: no test file and no benchmark of their own language is "
                           "designed for them, and no check is shown to enter their code by a knockout of it. The "
                           "receipt of this review names them to its owner, with the word of the manifest that gives "
                           "the job a build shell (build_shell_missing).",
}


def _review_plan(controller, named=0, scope_note=None, scope_public=None, could_keep=None, of_selection=()):
    """The plan as the review page shows it: the public view of the reviewed plan, with the time
    limits this job gets (the tier of the original's size, or the owner's own) and what the freeze
    steps are expected to cost as the first of its planning notes. Read-only lines (counts and
    times, no path) that the owner sees before submitting a job. A review with performance
    acceptance on says after them for what it is on and lists the project's performance claims,
    each with the words it quotes, the file and line of the repository they stand at and the
    capability it hangs on (performance_claims.review_notes); the page's note of what it contains
    then names the claims too, since a public page shows them to every visitor. A review without
    the setting has no such line and the notes it had. Where ``named`` checks of the
    default selection name files that no candidate holds (_check_notes, counted when the review
    started), a line says how many: the checks and the files are named in the receipt the owner
    got then. Where capabilities of the manifest carry a proposed contract
    (graph_contract.proposed_contracts, selected or not), a line counts them. ``scope_public``:
    the scope check of the selection the review opens with, in
    classes and counts with the review's switch (scope_check.public); the page gets it beside the
    plan through the public view's own whitelist. ``could_keep``: what else of the original could
    be kept (keep_rule.candidates, read when the review started), which the page lists before the
    Submit with the text to type; through the same whitelist. ``of_selection``: the codes of the
    audit's notes that name no check and are of the selection itself, a line each
    (_SELECTION_NOTES)."""
    from .capabilities import carried_overview
    from .code_size import carried_tokens
    plan = controller.plan
    # How much is carried, for the selection the page opens with and, by file and reason, for any other
    # (capabilities.carried_overview): beside the plan, through the view's whitelist like the scope check,
    # so that a view published again says the same.
    overview = carried_overview(plan, controller.root)
    shown = _public_plan({**plan, **({"scope_check": scope_public} if scope_public else {}),
                          # ``carried``: each carried file with its own reason, as a conversion's report says it
                          # and the page reads it (a file the rule kept in a capability that is kept in part).
                          **({"carried_files": overview, "carried": {"files": overview["files"]}} if overview else {}),
                          **({"carry_candidates": could_keep} if could_keep else {})},
                         carried_tokens(controller.root, plan.get("size_measurement")))
    notes = [controller.budget_note] + ([controller.freeze_note] if controller.freeze_note else [])
    # Performance acceptance, where the review has it on: for what, and the project's claims one by one.
    from . import performance_claims, performance_commands
    claimed = performance_claims.review_notes(controller._config.get("performance"), performance_claims.labels(plan),
                                              performance_commands.declared(plan.get("manifest")),
                                              performance_claims.review_ways(controller._config, plan))
    notes += claimed
    if named:
        notes.append(("%d check of the default selection names" if named == 1 else "%d checks of the default "
                      "selection name") % named + " files that other tools run or obey (a CI workflow, an "
                     "agent's settings). No candidate holds an author's file there, so a check that reads one "
                     "fails on every candidate. The receipt of this review names them to its owner "
                     "(check_names_tool_file).")
    for code in of_selection:
        notes.append(_SELECTION_NOTES.get(code) or (
            "The readiness audit of the selection this review opens with has a note of the selection itself. The "
            "receipt of this review says it to its owner (" + str(code) + ")."))
    if controller.inventory_notes:
        # In counts, as every line of the page: the receipt names the files to the owner.
        count = len(controller.inventory_notes)
        notes.append("Reading the original gave %d kind%s of note that the review was not refused for (a file "
                     "that is no production source and does not parse, a link to a directory without production "
                     "source, a file that could not be read or parsed and that this selection does not use). The "
                     "receipt of this review names the files to its owner (inventory_notes)."
                     % (count, "" if count == 1 else "s"))
    from .graph_contract import proposed_contracts
    marked = len(proposed_contracts(plan, everywhere=True))
    if marked:
        # Whatever the selection the page opens with: "All features" selects them too.
        notes.append(("%d capability of this manifest has" if marked == 1 else "%d capabilities of this manifest "
                      "have") % marked + " an external contract that is a proposal without evidence: nothing shows "
                     "which of the listed names users rely on, and helper functions may be among them. Each is "
                     "marked \"External contract (proposed)\" in its details; selecting one keeps its entries and "
                     "has tests designed for them.")
    if scope_note:
        # The scope check of the selection the review opens with, in counts (scope_check.summary). Its first
        # number is of the pairs a submission can be held back for; the guarded ones are said after it, so that
        # the note and the page's section on the check count the same things.
        notes.append(scope_note + _guarded_note(scope_public) + " The receipt of this review names the findings "
                                                                "to its owner; a submission makes the check again "
                                                                "for the selection it sends.")
    rest = shown["limitations"]
    if any(line.startswith("Performance claim ") for line in claimed):
        # A page that lists claims shows words of the project's documents and code: its own notes of what it
        # contains and of what it omits say so, and do not contradict each other.
        own = {_PUBLIC_NOTES[0]: performance_claims.PAGE_CONTAINS, _PUBLIC_NOTES[1]: performance_claims.PAGE_OMITS}
        rest = [own.get(note, note) for note in rest]
    shown["limitations"] = [*notes, *rest]
    return shown


def _save_plan(directory, plan, execution):
    """Save beside a review's page what the page holds as data (PLAN_RECORD): the plan as the page
    shows it and the page's routing, and nothing the page does not hold (viewer._human_payload).
    Written once, when the review starts; the page stays the review's own copy and is not read back."""
    write_json(directory / PLAN_RECORD, {"schema_version": 1, "plan": _human_payload(plan), "execution": execution},
               indent=None)


def _guarded_note(scope_public):
    """What a page's note of the scope check says after scope_check.summary where the check counts
    guarded pairs (``scope_public``: the check in classes and counts): the summary's "kept-to-removed
    references" are the pairs with a use that is not guarded, and these are counted apart from them
    (``guarded_pairs``) and hold no submission back. "" where there are none, also for a count that
    is no whole number. A number and fixed words: nothing of a finding."""
    classes = scope_public.get("classes") if isinstance(scope_public, dict) else None
    uses = classes.get("kept_uses_removed") if isinstance(classes, dict) else None
    guarded = uses.get("guarded_pairs") if isinstance(uses, dict) else None
    if type(guarded) is not int or not 0 < guarded <= 10 ** 9:
        return ""
    return (" %d more kept-to-removed reference%s counted apart from those above: every use goes through an "
            "import the kept code is written to do without (under TYPE_CHECKING, or in a try that catches the "
            "failed import), and no submission is held back for %s."
            % ((guarded, " is", "it") if guarded == 1 else (guarded, "s are", "them")))


def _worker():
    from .scope_check import JOB_RECORD
    started = time.time()
    config = _worker_config(sys.stdin.buffer)  # from start_execution_review; never saved
    directory = _directory(config["state_root"], config["review_id"])
    controller = ExecutionController(config["path"], config["manifest"], Path(config["state_root"]) / "jobs",
                                     allow_execution=True, **config["controller"])
    document = None
    if not config["api_only"]:
        output = directory / "review.html"
        shown = _review_plan(controller, config.get("noted_checks", 0), config.get("scope_note"), config.get("scope_public"),
                             config.get("carry_candidates"), config.get("noted_selection", ()))
        execution = {"mode": "api", "submit_url": "/api/jobs",
            "operation_contract_digest": controller.operation_contract_digest,
            "review_id": config["review_id"]}
        write_capability_view(shown, output, execution=execution)
        _save_plan(directory, shown, execution)
        document = output.read_bytes()
    server = ReviewServer(controller, port=config["port"], api_only=config["api_only"],
        auth_token=config["auth_token"], control_token=config["control_token"], document=document,
        public=config["public"], page_key=config["page_key"], submit=config["submit"],
        store=Path(config["state_root"]) / "code-index", scope_record=directory / JOB_RECORD, directory=directory,
        candidates=config.get("carry_candidates"))
    # The saved receipt names the bare address; the link with the page's key is made for the
    # caller from the review's private state (_safe_receipt).
    receipt = {"review_id": config["review_id"], "status": "starting", "url": server.url,
        "local_url": server.url, "public": False,
        "api_only": config["api_only"], "state_root": config["state_root"],
        **({"unattended": True} if config["unattended"] else {})}
    public_review = None
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": .1}, daemon=True)
    thread.start()
    def terminate(*_):
        raise SystemExit(0)
    previous_signals = {sig: signal.signal(sig, terminate) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        if config["public"]:  # never with api_only (see start_execution_review)
            from .public_review import PublicReview
            public_review = PublicReview(server, directory, manifest_sha256=controller.plan["manifest_sha256"],
                origin=config["public_origin"], cloudflared=config["cloudflared"],
                max_jobs=config["public_max_jobs"], port=config["public_port"])
            server.gateway = public_review.gateway  # the owner's own submission passes its quota too
            receipt.update(public_review.start())
        receipt["status"] = "ready"
        write_json(directory / "receipt.json", receipt)
        write_json(directory / "process.json", {"pid": os.getpid(), "status": "ready", "machine": _machine()})
        next_check = time.monotonic() + JOB_CHECK_SECONDS
        while thread.is_alive():
            if public_review and not public_review.alive():
                raise OSError("Public tunnel stopped; this review is no longer reachable")
            if time.monotonic() >= next_check:
                next_check = time.monotonic() + JOB_CHECK_SECONDS
                if _jobs_done(controller, config, started, server):
                    break  # Nothing left to run, resume or clean up: stop like review-stop.
            thread.join(timeout=.25)
    except Exception:
        receipt["status"] = "failed"
        receipt["error"] = "Review service could not keep its public page and live Submit API reachable; inspect private service.log and check the tunnel or configured origin"
        raise
    finally:
        if public_review:
            public_review.stop()
        server.end_chats()  # an agent run answering a chat message ends with the service
        server.shutdown()
        thread.join(timeout=3)
        server.server_close()
        if receipt["status"] != "failed":
            receipt["status"] = "stopped"
        write_json(directory / "receipt.json", receipt)
        write_json(directory / "process.json", {"pid": os.getpid(), "status": receipt["status"], "machine": _machine()})
        for sig, handler in previous_signals.items():
            signal.signal(sig, handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", action="store_true", required=True)
    parser.parse_args()
    _worker()
