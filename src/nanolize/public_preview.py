# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Expiring, single-page public capability previews through a Quick Tunnel.

The worker is independent of the invoking CLI/MCP process. It serves only a
freshly redacted capability page, not a project directory, and owns its tunnel
process for the lifetime of the preview. Local control uses a separate socket.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from collections import deque
from datetime import datetime, timedelta, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .records import read_json, write_json
from .confinement import detached_environment

DEFAULT_TTL = 3600
MAX_TTL = 86400
STARTUP_TIMEOUT = 90
PROVIDER = "cloudflare_quick_tunnel"
DOWNLOADS_URL = "https://developers.cloudflare.com/cloudflare-one/networks/connectors/cloudflare-tunnel/downloads/"
_ID = re.compile(r"[a-f0-9]{32}")
_ORIGIN = re.compile(r"https://[a-z0-9][a-z0-9-]*\.trycloudflare\.com(?=[\s\"/]|$)")
_WORKERS = {}
_WORKERS_LOCK = threading.Lock()


def _remember_worker(identity, process):
    with _WORKERS_LOCK:
        for key, child in list(_WORKERS.items()):
            if child.poll() is not None:
                child.wait()
                del _WORKERS[key]
        _WORKERS[identity] = process


def _reap_worker(identity, wait=False):
    with _WORKERS_LOCK:
        process = _WORKERS.get(identity)
    if process is None:
        return
    if wait:
        try:
            process.wait(timeout=2)
        except subprocess.TimeoutExpired:
            return
    if process.poll() is not None:
        with _WORKERS_LOCK:
            _WORKERS.pop(identity, None)


def _utc():
    return datetime.now(timezone.utc)


def _state_root():
    base = Path(os.environ.get("XDG_STATE_HOME", Path.home() / ".local" / "state"))
    return base.expanduser().absolute() / "nanolize" / "previews"


def _directory(preview_id):
    if not isinstance(preview_id, str) or _ID.fullmatch(preview_id) is None:
        raise ValueError("preview_id must be a 32-character preview identifier")
    path = _state_root() / preview_id
    if path.is_symlink():
        raise ValueError("Preview state cannot be a symbolic link")
    return path


def _read_json(path):
    return read_json(path, limit=128 * 1024)


def start_tunnel(binary, url, config_path):
    """Start a Cloudflare Quick Tunnel to one loopback URL; returns the process and a queue of its log lines.

    An empty configuration file and an environment without TUNNEL_/CLOUDFLARED_ settings keep any
    account or named-tunnel configuration out. Log lines are read on a thread into a bounded queue
    (extra lines are dropped), so cloudflared never blocks on its output.
    """
    config_path.write_text("{}\n")
    os.chmod(config_path, 0o600)
    environment = {key: value for key, value in os.environ.items() if not key.startswith(("TUNNEL_", "CLOUDFLARED_"))}
    process = subprocess.Popen(
        [binary, "tunnel", "--config", str(config_path), "--no-autoupdate", "--protocol", "http2",
         "--edge-ip-version", "4", "--url", url],
        stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", env=environment)
    lines = queue.Queue(maxsize=200)

    def read():
        try:
            for line in iter(lambda: process.stdout.readline(4096), ""):
                try:
                    lines.put_nowait(line)
                except queue.Full:
                    pass
        except (OSError, ValueError):  # the output closed while stopping
            pass
    threading.Thread(target=read, daemon=True).start()
    return process, lines


def stop_tunnel(process):
    """Terminate a tunnel this process started (never another PID), then close its output."""
    if process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=3)
    if process.stdout is not None:
        process.stdout.close()


def _receipt(state):
    return {
        key: state[key]
        for key in (
            "preview_id",
            "status",
            "provider",
            "public_url",
            "started_at",
            "expires_at",
            "ttl_seconds",
            "error",
        )
        if key in state
    }


def _binary(value):
    if value is None:
        value = shutil.which("cloudflared")
        if value is None:
            cached = (
                Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
                / "nanolize"
                / "tools"
                / "cloudflared"
            )
            value = str(cached) if cached.is_file() else None
    elif isinstance(value, str) and not any(char in value for char in ("/", "\\")):
        value = shutil.which(value) or value
    if value is None:
        raise ValueError(
            "Install cloudflared or pass --cloudflared PATH. Official downloads: " + DOWNLOADS_URL
        )
    path = Path(value).expanduser().resolve(strict=True)
    if not path.is_file() or not os.access(path, os.X_OK):
        raise ValueError("cloudflared must be an executable file")
    return str(path)


def _control(directory, action, timeout=2):
    config = _read_json(directory / "config.json")
    state = _read_json(directory / "state.json")
    port = state.get("control_port")
    if type(port) is not int or not 1 <= port <= 65535:
        raise ValueError("Preview worker has not opened its control endpoint")
    mutation = action in {"stop", "ready"}
    request = urllib.request.Request(
        f"http://127.0.0.1:{port}/{action}",
        headers={"X-nanolize-Control": config["control_token"]},
        data=b"" if mutation else None,
        method="POST" if mutation else "GET",
    )
    # A localhost control request must never be routed through an ambient proxy.
    with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(
        request, timeout=timeout
    ) as response:
        result = json.loads(response.read(128 * 1024))
    if result.get("preview_id") != directory.name:
        raise ValueError("Control endpoint does not match this preview")
    return result


def capability_preview_status(preview_id):
    """Read a local preview receipt without exposing worker control credentials."""
    directory = _directory(preview_id)
    state = _read_json(directory / "state.json")
    if state["status"] in {"expired", "stopped", "failed"}:
        _reap_worker(preview_id)
        return _receipt(state)
    try:
        return _receipt(_control(directory, "status"))
    except (OSError, ValueError, urllib.error.URLError):
        state["status"] = "unavailable"
        return _receipt(state)


def stop_capability_preview(preview_id):
    """Stop this preview through its private control channel, never by an arbitrary PID."""
    directory = _directory(preview_id)
    state = _read_json(directory / "state.json")
    if state["status"] in {"expired", "stopped", "failed"}:
        _reap_worker(preview_id, wait=True)
        return _receipt(state)
    try:
        result = _control(directory, "stop")
    except (OSError, ValueError, urllib.error.URLError):
        return capability_preview_status(preview_id)
    deadline = time.monotonic() + 8
    while time.monotonic() < deadline:
        state = _read_json(directory / "state.json")
        if state["status"] in {"stopped", "expired", "failed"}:
            _reap_worker(preview_id, wait=True)
            return _receipt(state)
        time.sleep(0.05)
    return _receipt(result)


def share_capability_preview(html_path, ttl_seconds=DEFAULT_TTL, cloudflared_path=None):
    """Publish a redacted generated nanolize view for an explicitly requested public preview.

    This starts a temporary external tunnel. The caller's request must authorize
    public sharing. No account token is needed and no executable is downloaded.
    A returned ready URL has served the exact public page over verified HTTPS.
    """
    from .public_view import render_public_preview
    from .tunnel_probe import verify_public_url

    if type(ttl_seconds) is not int or not 1 <= ttl_seconds <= MAX_TTL:
        raise ValueError(f"ttl_seconds must be an integer between 1 and {MAX_TTL}")
    binary = _binary(cloudflared_path)
    started = _utc()
    expires = started + timedelta(seconds=ttl_seconds)
    document = render_public_preview(html_path, expires.isoformat())
    preview_id = uuid.uuid4().hex
    directory = _directory(preview_id)
    directory.mkdir(mode=0o700, parents=True)
    os.chmod(directory, 0o700)
    page = directory / "page.html"
    page.write_bytes(document)
    os.chmod(page, 0o600)
    config = {
        "preview_id": preview_id,
        "control_token": secrets.token_urlsafe(32),
        "public_path": "/preview/" + secrets.token_hex(16) + "/",
        "cloudflared": binary,
        "ttl_seconds": ttl_seconds,
        "started_at": started.isoformat(),
        "expires_at": expires.isoformat(),
    }
    write_json(directory / "config.json", config)
    write_json(
        directory / "state.json",
        {
            "preview_id": preview_id,
            "status": "starting",
            "provider": PROVIDER,
            "public_url": None,
            "started_at": config["started_at"],
            "expires_at": config["expires_at"],
            "ttl_seconds": ttl_seconds,
        },
    )
    log = directory / "worker.log"
    with log.open("xb") as stream:
        os.chmod(log, 0o600)
        worker = subprocess.Popen(
            [sys.executable, "-m", "nanolize.public_preview", "--worker", str(directory)],
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            close_fds=True,
            env=detached_environment(),
        )
    _remember_worker(preview_id, worker)
    deadline = time.monotonic() + min(STARTUP_TIMEOUT, ttl_seconds)
    expected = hashlib.sha256(document).hexdigest()
    try:
        while time.monotonic() < deadline:
            state = _read_json(directory / "state.json")
            if state["status"] == "failed":
                raise ValueError(state.get("error", "Public preview tunnel failed"))
            if state["status"] in {"stopped", "expired"}:
                raise ValueError("Public preview ended before its URL became reachable")
            if state.get("public_url") and verify_public_url(state["public_url"], expected):
                # Provider logs only establish a connection. Persist ready only
                # after the exact page has actually been served over HTTPS.
                current = _control(directory, "ready")
                if current["status"] == "ready" and _utc() < expires and worker.poll() is None:
                    return _receipt(current)
                raise ValueError("Public preview expired while verifying its URL")
            if worker.poll() is not None:
                raise ValueError(
                    "Public preview worker exited before its URL became reachable; inspect "
                    + str(log)
                )
            time.sleep(1 if state.get("public_url") else 0.2)
        raise ValueError(
            "Public preview did not become reachable over HTTPS within the startup window; check outbound network access and DNS"
        )
    except BaseException:
        # This Popen object is our own newly launched worker, so termination
        # cannot target an unrelated process whose PID was later reused.
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=8)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait(timeout=3)
        current = _read_json(directory / "state.json")
        if current["status"] not in {"stopped", "expired", "failed"}:
            write_json(directory / "state.json", {**current, "status": "stopped"})
        _reap_worker(preview_id)
        raise


class _PreviewServer(ThreadingHTTPServer):
    daemon_threads = True


def _run_worker(directory):
    config = _read_json(directory / "config.json")
    state = _read_json(directory / "state.json")
    body = (directory / "page.html").read_bytes()
    remaining = max(
        0,
        min(
            config["ttl_seconds"],
            (datetime.fromisoformat(config["expires_at"]) - _utc()).total_seconds(),
        ),
    )
    deadline = time.monotonic() + remaining
    startup_deadline = time.monotonic() + min(STARTUP_TIMEOUT, remaining)
    stopped = threading.Event()
    lines = deque(maxlen=25)
    lock = threading.Lock()

    def save(**changes):
        with lock:
            state.update(changes)
            write_json(directory / "state.json", state)

    class PublicHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            self._respond(False)

        def do_HEAD(self):
            self._respond(True)

        def _respond(self, head):
            if time.monotonic() >= deadline or stopped.is_set():
                status, content = 410, b"This temporary preview has expired."
            elif self.path == config["public_path"]:
                status, content = 200, body
            else:
                status, content = 404, b"Not found."
            self.send_response(status)
            self.send_header(
                "Content-Type",
                "text/html; charset=utf-8" if status == 200 else "text/plain; charset=utf-8",
            )
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", "no-store, max-age=0")
            self.send_header("X-Robots-Tag", "noindex, nofollow, noarchive")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Referrer-Policy", "no-referrer")
            self.send_header(
                "Content-Security-Policy",
                "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; font-src data:; img-src data:; connect-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'",
            )
            self.end_headers()
            if not head:
                try:
                    self.wfile.write(content)
                except (BrokenPipeError, ConnectionResetError):
                    pass

    class ControlHandler(BaseHTTPRequestHandler):
        def log_message(self, *_args):
            pass

        def do_GET(self):
            self._respond(False)

        def do_POST(self):
            self._respond(True)

        def _respond(self, mutation):
            supplied = self.headers.get("X-nanolize-Control", "")
            if not hmac.compare_digest(supplied, config["control_token"]):
                self.send_error(403)
                return
            if self.path not in ({"/stop", "/ready"} if mutation else {"/status"}):
                self.send_error(404)
                return
            stop = self.path == "/stop"
            if self.path == "/ready":
                with lock:
                    if (
                        not state.get("public_url")
                        or stopped.is_set()
                        or time.monotonic() >= deadline
                    ):
                        self.send_error(409)
                        return
                    state["status"] = "ready"
                    write_json(directory / "state.json", state)
            if stop:
                stopped.set()
            with lock:
                result = _receipt({**state, **({"status": "stopping"} if stop else {})})
            content = json.dumps(result).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(content)))
            self.end_headers()
            self.wfile.write(content)

    public = _PreviewServer(("127.0.0.1", 0), PublicHandler)
    control = _PreviewServer(("127.0.0.1", 0), ControlHandler)
    threads = [
        threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        for server in (public, control)
    ]
    for thread in threads:
        thread.start()
    for name in ("SIGTERM", "SIGINT"):
        signal.signal(getattr(signal, name), lambda *_: stopped.set())
    save(control_port=control.server_port, origin_port=public.server_port, worker_pid=os.getpid())
    tunnel = None
    terminal = "stopped"
    try:
        tunnel, messages = start_tunnel(config["cloudflared"], f"http://127.0.0.1:{public.server_port}",
                                        directory / "cloudflared.yml")
        save(tunnel_pid=tunnel.pid)
        origin, registered = None, False
        while not stopped.is_set():
            if time.monotonic() >= deadline:
                terminal = "expired"
                break
            if state["status"] != "ready" and time.monotonic() >= startup_deadline:
                raise ValueError("Public preview startup was not confirmed over HTTPS")
            try:
                line = messages.get(timeout=0.1)
            except queue.Empty:
                line = None
            if line:
                lines.append(line.rstrip())
                match = _ORIGIN.search(line)
                if match:
                    origin = match.group()
                if "Registered tunnel connection" in line:
                    registered = True
                if origin and registered and not state.get("public_url"):
                    save(public_url=origin + config["public_path"])
            if tunnel.poll() is not None:
                raise ValueError("cloudflared exited: " + "\n".join(lines)[-3000:])
    except Exception as error:
        terminal = "failed"
        save(error=str(error))
    finally:
        stopped.set()
        public.shutdown()
        control.shutdown()
        public.server_close()
        control.server_close()
        if tunnel is not None:
            stop_tunnel(tunnel)
        save(status=terminal)
    return 0 if terminal != "failed" else 1


if __name__ == "__main__":
    if len(sys.argv) != 3 or sys.argv[1] != "--worker":
        raise SystemExit("This module is the nanolize public-preview worker; use nanolize share-preview")
    raise SystemExit(_run_worker(Path(sys.argv[2]).resolve(strict=True)))
