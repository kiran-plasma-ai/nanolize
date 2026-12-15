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
            "Public function sample_crate::alpha(s: &str) -> usize",
            "Public function sample_crate::gamma() -> bool",
            "Public enum sample_crate::Style",
            "Public struct sample_crate::Hidden(pub String)",
            "Public function sample_crate::inline_host::inner::nested(x: u8) -> u8",
            "Public function sample_crate::api::run(input: &[u8]) -> Result<(), &'static str>",
            'Public function sample_crate::gated(v: &str) -> String [cfg: feature = "extra"]',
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

    def test_nested_block_comments_and_hashed_raw_strings_hide_fake_items(self):
        source = (
            '/* outer /* inner */ pub fn fake() {} */\n'
            'pub fn raw() { let s = r##"pub fn also_fake() { " quoted "##; }\n'
            'pub fn real<\'a>(x: &\'a str) -> &\'a str { x }\n'
        )
        (self.root / "src" / "lib.rs").write_text(source)
        report = rust_contract.evidence(
            self.root, {"src/lib.rs"}, {"src/lib.rs": {}}, {"src/lib.rs": "core"})
        joined = "\n".join(report["entries"]["core"])
        self.assertIn("Public function sample_crate::raw", joined)
        self.assertIn("Public function sample_crate::real<'a>", joined)
        self.assertNotIn("fake", joined)

    def test_impl_methods_local_items_and_macro_bodies_are_not_root_items(self):
        source = (
            "pub struct Widget;\n"
            "impl Widget { pub fn render(&self) -> u8 { 1 } }\n"
            "pub fn render() -> u8 { 2 }\n"
            "pub fn outer() { pub fn inner() {} }\n"
            "macro_rules! m { () => { pub fn fake() {} }; }\n"
            "pub trait T { fn method(&self); }\n"
        )
        (self.root / "src" / "lib.rs").write_text(source)
        report = rust_contract.evidence(
            self.root, {"src/lib.rs"}, {"src/lib.rs": {}}, {"src/lib.rs": "core"})
        joined = "\n".join(report["entries"]["core"])
        self.assertIn("Public function sample_crate::render() -> u8", joined)
        self.assertIn("Public function sample_crate::outer()", joined)
        self.assertIn("Public struct sample_crate::Widget", joined)
        self.assertIn("Public trait sample_crate::T", joined)
        for absent in ("&self", "inner", "fake", "method"):
            self.assertNotIn(absent, joined)

    def test_named_module_reexports_and_cfg_propagate_to_public_surface(self):
        (self.root / "src" / "imp.rs").write_text("pub fn f(x: u8) -> u8 { x }\npub(crate) fn hidden() {}\n")
        (self.root / "src" / "gated.rs").write_text("pub fn g() {}\n")
        (self.root / "src" / "lib.rs").write_text(
            "mod imp;\n"
            "pub use imp as v1;\n"
            "pub use imp::{self as v2};\n"
            '#[cfg(feature = "extra")]\npub mod gated;\n')
        (self.root / "tests" / "cli.rs").write_text("use sample_crate::{v1, v2};\nfn main() { v1::f(1); }\n")
        inventory = {name: {} for name in ("src/lib.rs", "src/imp.rs", "src/gated.rs")}
        every = set(inventory) | {"tests/cli.rs"}
        report = rust_contract.evidence(self.root, every, inventory, {name: "core" for name in inventory})
        joined = "\n".join(report["entries"]["core"])
        self.assertIn("Public function sample_crate::v1::f(x: u8) -> u8", joined)
        self.assertIn("Public function sample_crate::v2::f(x: u8) -> u8", joined)
        self.assertIn('Public function sample_crate::gated::g() [cfg: feature = "extra"]', joined)
        self.assertNotIn("hidden", joined)
        self.assertEqual(report["unresolved"], [])

    def test_extern_ffi_declarations_and_leading_self_reexports_stay_external(self):
        (self.root / "Cargo.toml").write_text('[package]\nname = "my-ffi"\nversion = "0.1.0"\n')
        (self.root / "src" / "lib.rs").write_text(
            'extern "C" { pub fn c_add(a: u8, b: u8) -> u8; }\n'
            "pub use self::imp::m;\n"
            "mod imp { pub fn m() -> u8 { 1 } }\n"
        )
        converted, report = graph_contract.convert(
            self.root,
            {
                "schema_version": 1, "name": "FFI", "goal": "Keep FFI symbols",
                "capabilities": [{"id": "core", "label": "Core", "parent": None, "required": True,
                                  "paths": ["src/lib.rs"], "depends_on": []}],
                "checks": [],
            },
        )
        joined = "\n".join(converted["capabilities"][0]["interface"])
        self.assertEqual(converted["capabilities"][0]["surface"], "external")
        self.assertIn("Public function my_ffi::c_add(a: u8, b: u8) -> u8", joined)
        self.assertIn("Public function my_ffi::m() -> u8", joined)
        self.assertNotIn("c_add", "\n".join(report["rust_modules"]["private_names"]))

    def test_cyclic_module_aliases_terminate_and_nested_module_alias_imports_resolve(self):
        (self.root / "src" / "a.rs").write_text(
            "pub use crate::b as x;\npub use crate::b as z;\npub fn fa() {}\n")
        (self.root / "src" / "b.rs").write_text(
            "pub use crate::a as y;\npub use crate::a as w;\npub fn fb() {}\n")
        (self.root / "src" / "lib.rs").write_text(
            "pub mod a;\npub mod b;\npub mod api { pub use crate::a as v1; }\n"
            "pub mod chain { pub use crate::api::v1 as v2; }\npub static mut ROOT: u8 = 0;\n")
        (self.root / "tests" / "cli.rs").write_text(
            "use sample_crate::{api::v1, chain::v2};\nfn main() { v1::fa(); v2::fb(); }\n")
        inventory = {name: {} for name in ("src/lib.rs", "src/a.rs", "src/b.rs")}
        report = rust_contract.evidence(self.root, set(inventory) | {"tests/cli.rs"}, inventory,
                                        {name: "core" for name in inventory})
        joined = "\n".join(report["entries"]["core"])
        self.assertLess(len(report["entries"]["core"]), 100, "cyclic module aliases must not expand exponentially")
        self.assertIn("Public function sample_crate::a::fa()", joined)
        self.assertIn("Public function sample_crate::b::fb()", joined)
        self.assertIn("Public function sample_crate::api::v1::fa()", joined)
        self.assertIn("Public function sample_crate::chain::v2::fa()", joined)
        self.assertIn("Public function sample_crate::chain::v2::x::fb()", joined)
        self.assertIn("Public static sample_crate::ROOT: u8", joined)
        self.assertEqual(report["unresolved"], [])

    def test_custom_lib_path_auto_bins_and_non_utf8_fixtures_do_not_crash(self):
        for name in ("lib.rs", "facade.rs", "hidden.rs"):
            (self.root / "src" / name).unlink()
        (self.root / "Cargo.toml").write_text(
            '[package]\nname = "custom-layout"\nversion = "0.1.0"\n'
            '[lib]\npath = "src/custom.rs"\n'
            '[[bin]]\nname = "tool"\n')
        (self.root / "src" / "bin" / "tool").mkdir(parents=True)
        (self.root / "src" / "bin" / "tool" / "main.rs").write_text("fn main() {}\n")
        (self.root / "src" / "bin" / "extra.rs").write_text("fn main() {}\n")
        (self.root / "src" / "api.rs").write_text("pub fn run() {}\n")
        (self.root / "src" / "custom.rs").write_text("pub mod api;\n")
        (self.root / "tests" / "fixture.rs").write_bytes(b"\xff\xfe")
        manifest = {
            "schema_version": 1, "name": "Custom", "goal": "Keep the library API",
            "capabilities": [{"id": "core", "label": "Core", "parent": None, "required": True,
                              "paths": ["src/custom.rs", "src/api.rs", "src/bin"], "depends_on": []}],
            "checks": [],
        }
        converted, report = graph_contract.convert(self.root, manifest)
        self.assertEqual(report["rust_modules"]["entry_points_not_found"], [])
        self.assertEqual(set(report["rust_modules"]["covered_files"]),
                         {"src/custom.rs", "src/api.rs", "src/bin/tool/main.rs", "src/bin/extra.rs"})
        self.assertIn("tests/fixture.rs", report["rust_modules"]["unreadable"])
        joined = "\n".join(converted["capabilities"][0]["interface"])
        self.assertIn("Public function custom_layout::api::run()", joined)
        self.assertIn("Public binary tool", joined)
        self.assertIn("Public binary extra", joined)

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
