# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static Rust contract evidence (nanolize.rust_contract): pub items, facades, visibility,
attributes, and test/example imports, with nothing executed."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nanolize import graph_contract, rust_contract

LIB = '''//! Crate docs with an unmatched " quote and { brace.
mod hidden;
mod facade;
pub mod api;
pub mod inline_host {
    pub mod inner {
        pub fn nested(x: u8) -> u8 { x }
    }
    pub struct InlineHost;
}
pub use facade::{alpha, beta as gamma};
pub use hidden::*;
#[doc(hidden)]
pub fn secret() {}
#[cfg(feature = "extra")]
pub fn gated(v: &str) -> String { v.into() }
pub(crate) fn internal_only() {}
pub const MAX: usize = 10;
pub static NAME: &str = "x; mod fake {}";
pub type Alias = Vec<u8>;
'''

FACADE = '''pub struct Facade { pub x: u8 }
pub fn alpha(s: &str) -> usize { s.len() }
pub fn beta() -> bool { true }
'''

HIDDEN = '''pub enum Style { A, B }
pub struct Hidden(pub String);
'''

API = '''pub fn run(input: &[u8]) -> Result<(), &'static str> { Ok(()) }
pub use crate::facade::alpha;
'''

TEST_RS = '''use sample_crate::{alpha, api};
use sample_crate::api::{self, run};
fn main() { let _ = api::run(b""); }
'''


class RustContractTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        (self.root / "src").mkdir()
        (self.root / "tests").mkdir()
        (self.root / "Cargo.toml").write_text('[package]\nname = "sample-crate"\nversion = "0.1.0"\n')
        (self.root / "src" / "lib.rs").write_text(LIB)
        (self.root / "src" / "facade.rs").write_text(FACADE)
        (self.root / "src" / "hidden.rs").write_text(HIDDEN)
        (self.root / "src" / "api.rs").write_text(API)
        (self.root / "tests" / "cli.rs").write_text(TEST_RS)
        self.inventory = {name: {} for name in ("src/lib.rs", "src/facade.rs", "src/hidden.rs", "src/api.rs")}
        self.every = set(self.inventory) | {"tests/cli.rs", "Cargo.toml"}
        self.owner = {name: "core" for name in self.inventory}

    def test_public_surface_follows_facades_globs_and_inline_modules(self):
        report = rust_contract.evidence(self.root, self.every, self.inventory, self.owner)
        entries = report["entries"]["core"]
        joined = "\n".join(entries)
        for expected in (
            "Public function sample_crate::alpha (s: &str) -> usize",
            "Public function sample_crate::gamma () -> bool",
            "Public enum sample_crate::Style",
            "Public struct sample_crate::Hidden (pub String)",
            "Public function sample_crate::inline_host::inner::nested (x: u8) -> u8",
            "Public function sample_crate::api::run (input: &[u8]) -> Result<(), &'static str>",
            'Public function sample_crate::gated (v: &str) -> String [cfg: feature = "extra"]',
            "Public const sample_crate::MAX: usize",
            'Public static sample_crate::NAME: &str',
            "Public type sample_crate::Alias",
        ):
            self.assertIn(expected, joined)
        for absent in ("secret", "internal_only", "fake"):
            self.assertNotIn(absent, joined)
        self.assertEqual(report["unresolved"], [])
        self.assertEqual(report["users"], 1)

    def test_barrel_owner_also_gets_reexported_entries(self):
        owner = {**self.owner, "src/lib.rs": "app", "src/facade.rs": "facade"}
        report = rust_contract.evidence(self.root, self.every, self.inventory, owner)
        self.assertIn("Public function sample_crate::alpha", "\n".join(report["entries"]["facade"]))
        self.assertIn("Public function sample_crate::alpha", "\n".join(report["entries"]["app"]))

    def test_convert_marks_rust_capabilities_external_without_structure_kept(self):
        manifest = {
            "schema_version": 1, "name": "Sample", "goal": "Keep the library API",
            "capabilities": [
                {"id": "app", "label": "App", "parent": None, "required": True,
                 "paths": ["src/lib.rs"], "depends_on": ["core"]},
                {"id": "core", "label": "Core", "parent": "app", "required": True,
                 "paths": ["src/facade.rs", "src/hidden.rs", "src/api.rs"], "depends_on": []},
            ],
            "checks": [],
        }
        converted, report = graph_contract.convert(self.root, manifest)
        self.assertNotIn("not_converted", report)
        self.assertEqual(report.get("structure_kept", []), [])
        self.assertEqual(report["rust_modules"]["files"], 4)
        by_id = {c["id"]: c for c in converted["capabilities"]}
        self.assertEqual(by_id["core"]["surface"], "external")
        self.assertIn("Public function sample_crate::alpha", "\n".join(by_id["core"]["interface"]))
        self.assertTrue(any("Of Rust, 4 files were read" in line for line in report["limitations"]))

    def test_no_cargo_manifest_and_binary_only_crate(self):
        empty = rust_contract.evidence(self.root / "missing", set(), {}, {})
        self.assertEqual(empty["entries"], {})

        (self.root / "Cargo.toml").write_text('[package]\nname = "bin-only"\nversion = "0.1.0"\n')
        (self.root / "src" / "main.rs").write_text("fn main() {}\n")
        (self.root / "tests" / "cli.rs").write_text(
            'fn main() { let _ = env!("CARGO_BIN_EXE_bin-only"); }\n')
        report = rust_contract.evidence(
            self.root, {"src/main.rs", "tests/cli.rs"}, {"src/main.rs": {}}, {"src/main.rs": "app"})
        self.assertIn("Public binary bin-only", "\n".join(report["entries"]["app"]))


if __name__ == "__main__":
    unittest.main()
