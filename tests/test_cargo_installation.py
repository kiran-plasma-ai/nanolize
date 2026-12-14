# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Installation steps that start with {cargo}: Cargo of the step's PATH, its target directory in
{environment}, and before/after runtime metadata standing in for Python's."""

from __future__ import annotations

import os
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from nanolize import execution, verification, workflow

CARGO = """#!/bin/sh
if [ "$1" = "--version" ]; then echo 'cargo 1.85.0 (test)'; exit 0; fi
case "$CARGO_TARGET_DIR" in */environment/cargo-target) ;; *) exit 11;; esac
[ "$1" = build ] && [ "$2" = --release ] && [ "$3" = --manifest-path ] && [ -f "$4" ] || exit 12
mkdir -p "$CARGO_TARGET_DIR/release"
printf '#!/bin/sh\\necho demo-crate 0.1.0\\n' > "$CARGO_TARGET_DIR/release/demo-crate"
chmod 755 "$CARGO_TARGET_DIR/release/demo-crate"
exit %d
"""


def installation(directory, cargo_exit=0):
    (directory / "bin").mkdir(parents=True)
    (directory / "bin" / "cargo").write_text(CARGO % cargo_exit)
    os.chmod(directory / "bin" / "cargo", 0o755)
    return directory / "bin"


@unittest.skipUnless(os.name == "posix", "the stand-in for cargo is a shell script")
class CargoInstallationTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.base = Path(temporary.name).resolve()
        self.root = self.base / "repo"
        (self.root / "src").mkdir(parents=True)
        (self.root / "Cargo.toml").write_text('[package]\nname = "demo-crate"\nversion = "0.1.0"\n')
        (self.root / "src" / "main.rs").write_text('fn main() { println!("ok"); }\n')
        for arguments in (["init", "-q"], ["add", "--all"],
                          ["-c", "user.name=Fixture", "-c", "user.email=fixture@example.test", "commit", "-qm", "Files"]):
            subprocess.run(["/usr/bin/git", *arguments], cwd=self.root, check=True, capture_output=True)
        self.bin = installation(self.base / "cargo-bin")
        self.own = {"env": {"PATH": str(self.bin) + os.pathsep + "/usr/bin:/bin"}, "sandbox": "none"}

    def check(self, steps):
        return workflow.check_installation(self.root, steps, allow_execution=True)

    def test_installation_programs_accept_cargo_and_refuse_unknown_programs(self):
        steps = [{"name": "build", "argv": ["{cargo}", "build", "--release"]}]
        self.assertEqual([step["argv"][0] for step in execution._installation_checks(steps)], ["{cargo}"])
        for program in ("cargo", "/usr/bin/cargo", "{rustc}", "sh"):
            with self.subTest(program=program), self.assertRaisesRegex(ValueError, "or with {cargo}"):
                self.check([{"name": "step", "argv": [program, "build"]}])

    def test_build_and_smoke_run_from_scratch_target_dir(self):
        report = self.check([
            {"name": "build", "argv": ["{cargo}", "build", "--release", "--manifest-path", "{repo}/Cargo.toml"], **self.own},
            {"name": "smoke", "argv": ["{cargo}", "--version"], **self.own},
        ])
        self.assertEqual((report["status"], [row["status"] for row in report["results"]]),
                         ("passed", ["passed", "passed"]))
        self.assertEqual((report["environment_creation"]["status"], report["environment_creation"]["reason"]),
                         ("not_run", "no_python_step"))
        self.assertTrue(report["source_and_contract_unchanged"])
        self.assertTrue(report["installation_copy"]["unchanged"])
        self.assertEqual(report["isolation"]["cargo_steps"], 2)
        self.assertTrue(report["isolation"]["cargo_target_in_environment"])
        recorded = {str(self.bin / "cargo"): {"status": "recorded", "version": "cargo 1.85.0 (test)"}}
        self.assertEqual(report["cargo_runtimes"], {"before": recorded, "after": recorded})
        self.assertTrue(report["environment_metadata_complete"])
        self.assertTrue(any("{cargo}" in line for line in report["limitations"]))

    def test_missing_cargo_fails_and_skips_rest(self):
        nowhere = {"PATH": str(self.base / "empty")}
        report = self.check([{"name": "build", "argv": ["{cargo}", "build"], "env": nowhere},
                             {"name": "smoke", "argv": ["{cargo}", "--version"], **self.own}])
        self.assertEqual(report["status"], "failed")
        self.assertEqual([(row["status"], row.get("reason")) for row in report["results"]],
                         [("failed", "program_not_found"), ("not_run", "previous_installation_step_failed")])

    def test_failing_or_silent_cargo_does_not_pass(self):
        failing = installation(self.base / "broken", cargo_exit=7)
        report = self.check([{"name": "build", "argv": ["{cargo}", "build", "--release", "--manifest-path", "{repo}/Cargo.toml"],
                              "env": {"PATH": str(failing) + os.pathsep + "/usr/bin:/bin"}, "sandbox": "none"}])
        self.assertEqual((report["status"], report["results"][0]["exit_code"]), ("failed", 7))

        silent = installation(self.base / "silent")
        (silent / "cargo").write_text(CARGO.replace("echo 'cargo 1.85.0 (test)'; exit 0", "exit 1") % 0)
        report = self.check([{"name": "build", "argv": ["{cargo}", "build", "--release", "--manifest-path", "{repo}/Cargo.toml"],
                              "env": {"PATH": str(silent) + os.pathsep + "/usr/bin:/bin"}, "sandbox": "none"}])
        self.assertEqual((report["results"][0]["status"], report["environment_metadata_complete"], report["status"]),
                         ("passed", False, "failed"))


@unittest.skipUnless(os.name == "posix", "the timing stand-in is a shell script")
class CargoOutputComparisonTests(unittest.TestCase):
    def run_summary(self, seconds, passed=23, failed=0, *, program="cargo"):
        status = "ok" if failed == 0 else "FAILED"
        script = f"printf 'running {passed + failed} tests\\ntest result: {status}. {passed} passed; {failed} failed; 0 ignored; 0 measured; 0 filtered out; finished in {seconds}s\\n\\n'\n"
        with tempfile.TemporaryDirectory() as directory:
            binary = Path(directory) / program
            binary.write_text("#!/bin/sh\n" + script)
            binary.chmod(0o755)
            argv = [str(binary), "test"] if program == "cargo" else [str(binary), "-c", script]
            return verification._run_process(
                Path(directory), {"name": "golden", "argv": argv,
                                  "compare": "output", "timeout": 10, "sandbox": "none"})

    def test_cargo_wall_time_is_unnamed_for_output_digest(self):
        first, second = self.run_summary("0.21"), self.run_summary("12.34")
        self.assertEqual((first["status"], second["status"]), ("passed", "passed"))
        self.assertEqual(first["stdout_sha256"], second["stdout_sha256"])
        self.assertIn("finished in 0.21s", first["stdout"])
        self.assertIn("finished in 12.34s", second["stdout"])

    def test_pass_counts_and_failed_summaries_still_differ(self):
        self.assertNotEqual(self.run_summary("0.21")["stdout_sha256"],
                            self.run_summary("0.21", passed=22, failed=1)["stdout_sha256"])
        self.assertNotEqual(self.run_summary("0.21", passed=23)["stdout_sha256"],
                            self.run_summary("0.21", passed=22)["stdout_sha256"])

    def test_non_cargo_output_with_finished_in_is_not_normalized(self):
        first = self.run_summary("0.21", program="sh")
        second = self.run_summary("12.34", program="sh")
        self.assertEqual((first["status"], second["status"]), ("passed", "passed"))
        self.assertNotEqual(first["stdout_sha256"], second["stdout_sha256"])

    def test_cargo_check_sets_toolchain_homes_and_shared_side_target_dir(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            rustup, cargo_home, cache = home / "rustup", home / "cargo", home / "cache"
            for path in (rustup, cargo_home / "registry" / "cache", cache):
                path.mkdir(parents=True)
            check = {"name": "t", "argv": ["cargo", "test", "--offline"], "compare": "exit",
                     "env": {"RUSTUP_HOME": str(rustup), "CARGO_HOME": str(cargo_home)},
                     "caches": [str(cache)]}
            prepared = verification._cargo_check(check)
            self.assertEqual(prepared["env"]["CARGO_TARGET_DIR"], str(cache / "cargo-target"))
            self.assertIn(str(rustup), prepared["assets"])
            # check_sandbox mounts the host read-only and shadows caches[0] with the side store,
            # so CARGO_HOME must be a per-run scratch dir borrowing the host's cache read-only.
            self.assertNotIn(str(cargo_home), prepared["assets"])
            self.assertEqual(prepared["_cargo_scratch_home"], str(cargo_home))
            self.assertFalse((cache / "cargo-home").exists())
            # A check's explicit target dir and non-Cargo commands are left untouched.
            explicit = {**check, "env": {**check["env"], "CARGO_TARGET_DIR": "/tmp/custom"}}
            self.assertEqual(verification._cargo_check(explicit)["env"]["CARGO_TARGET_DIR"], "/tmp/custom")
            plain = {"name": "p", "argv": ["pytest", "-q"]}
            self.assertIs(verification._cargo_check(plain), plain)

    @unittest.skipUnless(os.name == "posix", "the stand-in for cargo is a shell script")
    def test_cargo_check_with_side_cache_under_sandboxed_store_sees_prepared_home(self):
        from nanolize import check_sandbox
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            host_home = root / "host-cargo"
            (host_home / "registry" / "cache").mkdir(parents=True)
            (host_home / "git" / "db").mkdir(parents=True)
            outside = tempfile.TemporaryDirectory()
            self.addCleanup(outside.cleanup)
            cache = Path(outside.name) / "cache"
            cache.mkdir()
            binary = root / "cargo"
            binary.write_text(
                '#!/bin/sh\n'
                '[ "$CARGO_HOME/registry/cache" -ef "' + str(host_home / "registry" / "cache") + '" ] || exit 21\n'
                '[ "$CARGO_HOME/git/db" -ef "' + str(host_home / "git" / "db") + '" ] || exit 22\n'
                'mkdir -p "$CARGO_HOME/registry/src/pkg" "$CARGO_HOME/git/checkouts/repo" "$CARGO_TARGET_DIR"\n'
                'touch "$CARGO_HOME/.package-cache" "$CARGO_TARGET_DIR/artifact"\n'
                '[ -f "$CARGO_HOME/.package-cache" ] && [ -f "$CARGO_TARGET_DIR/artifact" ] || exit 23\n'
                'echo "home=$CARGO_HOME target=$CARGO_TARGET_DIR"\n')
            binary.chmod(0o755)
            manifest = {"cache_directories": [str(cache)]}
            with mock.patch.dict(os.environ, {"CARGO_HOME": str(host_home)}), \
                    check_sandbox.sided("original", manifest=manifest):
                check = verification._cargo_check({
                    "name": "t", "argv": [str(binary), "test", "--offline"], "compare": "output",
                    "timeout": 10, "caches": [str(cache)]})
                result = verification._run_process(root, check)
                self.assertEqual(result["status"], "passed", result)
                home_part, target_part = result["stdout"].strip().split(" ", 1)
                scratch = Path(home_part.split("=", 1)[1])
                target = Path(target_part.split("=", 1)[1])
                self.assertFalse(scratch.exists(), "scratch CARGO_HOME must be cleaned up")
                self.assertEqual(target, cache / "cargo-target")
                self.assertTrue(any(cache.rglob("artifact")), "artifact must land in the mounted side store")
            self.assertFalse((cache / "cargo-home").exists())
            self.assertFalse((cache / "cargo-target").exists(), "target dir must live in the side store, not bare caches[0]")
            self.assertFalse((host_home / ".package-cache").exists())

    @unittest.skipUnless(os.name == "posix", "the stand-in for cargo is a shell script")
    def test_cargo_check_without_side_cache_writes_lock_in_scratch_home(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            host_home = root / "host-cargo"
            (host_home / "registry" / "cache").mkdir(parents=True)
            binary = root / "cargo"
            binary.write_text('#!/bin/sh\nmkdir -p "$CARGO_HOME/registry/src/pkg"\n'
                              'touch "$CARGO_HOME/.package-cache" "$CARGO_HOME/registry/src/pkg/lib.rs"\n'
                              'echo "home=$CARGO_HOME"\n')
            binary.chmod(0o755)
            with mock.patch.dict(os.environ, {"CARGO_HOME": str(host_home)}):
                check = verification._cargo_check({
                    "name": "t", "argv": [str(binary), "test", "--offline"], "compare": "output",
                    "timeout": 10, "sandbox": "none"})
            result = verification._run_process(root, check)
            self.assertEqual(result["status"], "passed", result)
            scratch = Path(result["stdout"].strip().split("=", 1)[1])
            self.assertNotEqual(scratch, host_home)
            self.assertFalse(scratch.exists(), "scratch CARGO_HOME must be cleaned up after the run")
            self.assertFalse((host_home / ".package-cache").exists())


if __name__ == "__main__":
    unittest.main()
