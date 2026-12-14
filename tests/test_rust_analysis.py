# Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Static Rust function metrics (nanolize.rust_analysis) and their place in `inspect`."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from nanolize import analysis, rust_analysis

SOURCE = '''fn branchy(x: Option<u8>) -> u8 {
    let v = match x {
        Some(a) if a > 10 && a < 20 => a,
        Some(a) => a,
        None => 0,
    };
    if v == 0 || v == 1 {
        for i in 0..v {
            while i > 2 {
                if let Some(y) = Some(i) { return y?; }
            }
        }
    } else if v > 5 {
        let z: u8 = Some(v).unwrap_or_else(|| 1);
    }
    v
}

impl Widget {
    pub fn render(&self) -> String {
        format!("if {{ not_code }}") // while false {}
    }
}

fn dup_a() -> u8 { 1 + 2 }
fn dup_b() -> u8 { 3 + 4 }
'''


class RustAnalysisTests(unittest.TestCase):
    def test_branch_nesting_literals_and_impl_method_names(self):
        facts = rust_analysis.analyze_rust(SOURCE, "src/lib.rs")
        fns = {fn["name"]: fn for fn in facts["functions"]}
        self.assertEqual(set(fns), {"branchy", "Widget::render", "dup_a", "dup_b"})
        # match arms (3) + guard if (1) + && (1) + if (1) + || (1) + for (1) + while (1) + if let (1) + ? (1) + else if (1) = 13
        self.assertEqual(fns["branchy"]["branches"], 13)
        self.assertEqual(fns["branchy"]["nesting"], 4)
        # "if {" inside format! and "// while false" in a comment count nothing.
        self.assertEqual(fns["Widget::render"]["branches"], 0)
        self.assertEqual(fns["Widget::render"]["nesting"], 0)
        # Different literals keep different body hashes.
        self.assertNotEqual(fns["dup_a"]["body_hash"], fns["dup_b"]["body_hash"])

    def test_inspect_reports_rust_complex_functions_without_unsupported_limitation(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "src").mkdir()
            (root / "src" / "lib.rs").write_text(SOURCE)
            report = analysis.inspect_repository(root)
            self.assertEqual(report["metrics"]["function_count"], 4)
            names = [c["locations"][0]["symbol"] for c in report["candidates"]
                     if c["kind"] == "complex_function"]
            self.assertIn("branchy", names)
            self.assertFalse(any("no semantic analysis: .rs" in line for line in report["limitations"]))


if __name__ == "__main__":
    unittest.main()
