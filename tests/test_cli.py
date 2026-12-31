"""End-to-end CLI runs on the dry-run path, in a temporary store."""

import contextlib
import io
import json
import os
import tempfile
import unittest

from llm_fit import cli, store


def run_cli(*argv):
    """Run the CLI and return (exit_code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        code = cli.main(list(argv))
    return code, out.getvalue(), err.getvalue()


class CliTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.db = os.path.join(self.dir.name, "results.db")

    def tearDown(self):
        self.dir.cleanup()

    def test_detect_json(self):
        code, out, _ = run_cli("detect", "--json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertIn("hardware_class", data)
        self.assertIn("total_ram_gb", data)

    def test_detect_text(self):
        code, out, _ = run_cli("detect")
        self.assertEqual(code, 0)
        self.assertIn("hardware class", out)

    def test_bench_dry_run_writes_synthetic_rows(self):
        code, out, _ = run_cli("bench", "--dry-run", "--store", self.db)
        self.assertEqual(code, 0)
        self.assertIn("synthetic", out)
        conn = store.connect(self.db)
        try:
            rows = store.all_runs(conn)
            self.assertTrue(rows)
            self.assertTrue(all(row["synthetic"] == 1 for row in rows))
        finally:
            conn.close()

    def test_bench_without_models_asks_for_input(self):
        code, _, err = run_cli("bench", "--store", self.db)
        self.assertEqual(code, 2)
        self.assertIn("at least one model path", err)

    def test_bench_without_llama_cpp_explains_the_options(self):
        code, _, err = run_cli("bench", "--store", self.db, "/tmp/does-not-exist.gguf")
        self.assertEqual(code, 1)
        self.assertTrue(
            "llama.cpp not found" in err or "no such file" in err,
            err,
        )

    def test_fit_reports_the_largest_usable_model(self):
        run_cli("bench", "--dry-run", "--store", self.db)
        code, out, _ = run_cli("fit", "--store", self.db)
        self.assertEqual(code, 0)
        self.assertIn("Largest model at a usable speed", out)
        self.assertIn("synthetic", out)

    def test_fit_on_an_empty_store_says_so(self):
        code, _, err = run_cli("fit", "--store", self.db)
        self.assertEqual(code, 1)
        self.assertIn("no runs stored", err)

    def test_leaderboard_writes_html(self):
        run_cli("bench", "--dry-run", "--store", self.db)
        out_path = os.path.join(self.dir.name, "page.html")
        code, out, _ = run_cli("leaderboard", "--store", self.db, "--out", out_path)
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(out_path))
        with open(out_path, encoding="utf-8") as handle:
            html = handle.read()
        self.assertIn("Synthetic data", html)
        self.assertIn("hardware classes", out)

    def test_leaderboard_on_an_empty_store_fails_cleanly(self):
        code, _, err = run_cli("leaderboard", "--store", self.db,
                               "--out", os.path.join(self.dir.name, "x.html"))
        self.assertEqual(code, 1)
        self.assertIn("no runs", err)

    def test_export_then_import(self):
        run_cli("bench", "--dry-run", "--store", self.db)
        export_path = os.path.join(self.dir.name, "runs.json")
        code, _, _ = run_cli("export", "--store", self.db, "--out", export_path)
        self.assertEqual(code, 0)

        second = os.path.join(self.dir.name, "second.db")
        code, out, _ = run_cli("import", "--store", second, "--file", export_path)
        self.assertEqual(code, 0)
        self.assertIn("imported", out)

        conn = store.connect(self.db)
        first_count = store.count(conn)
        conn.close()
        conn = store.connect(second)
        try:
            self.assertEqual(store.count(conn), first_count)
        finally:
            conn.close()

    def test_demo_writes_example_artifacts(self):
        out_dir = os.path.join(self.dir.name, "examples")
        code, out, _ = run_cli("demo", "--out", out_dir)
        self.assertEqual(code, 0)
        self.assertTrue(os.path.exists(os.path.join(out_dir, "leaderboard.html")))
        self.assertTrue(os.path.exists(os.path.join(out_dir, "sample-results.json")))
        self.assertFalse(os.path.exists(os.path.join(out_dir, "results.db")))
        self.assertIn("synthetic", out)


if __name__ == "__main__":
    unittest.main()
