"""Results store: schema, round trips, filtering."""

import json
import os
import tempfile
import unittest

from llm_fit import store


def make_run(**overrides):
    base = dict(
        hardware_class="laptop-16gb",
        cpu_model="AMD Ryzen 7 7840U",
        physical_cores=8,
        logical_cores=16,
        total_ram_gb=15.5,
        model_name="Llama-3.1-8B-Instruct",
        params_b=8.03,
        quant="Q4_K_M",
        context_len=2048,
        tool="llama-bench",
        tool_version="b4123",
        pp_tok_s=95.0,
        tg_tok_s=7.3,
        ram_peak_gb=6.1,
        wall_time_s=42.5,
        threads=8,
    )
    base.update(overrides)
    run = store.RunResult(**base)
    run.run_id = overrides.get("run_id") or f"run-{run.hardware_class}-{run.model_name}-{run.context_len}"
    return run


class StoreTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = os.path.join(self.dir.name, "results.db")
        self.conn = store.connect(self.path)

    def tearDown(self):
        self.conn.close()
        self.dir.cleanup()

    def test_schema_is_created(self):
        tables = {row["name"] for row in self.conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        )}
        self.assertIn("runs", tables)
        self.assertIn("meta", tables)

    def test_insert_and_read_back(self):
        store.insert_run(self.conn, make_run())
        rows = store.all_runs(self.conn)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["model_name"], "Llama-3.1-8B-Instruct")
        self.assertAlmostEqual(rows[0]["tg_tok_s"], 7.3)
        self.assertEqual(rows[0]["synthetic"], 0)

    def test_synthetic_flag_is_stored_as_integer(self):
        store.insert_run(self.conn, make_run(synthetic=True))
        self.assertEqual(store.all_runs(self.conn)[0]["synthetic"], 1)

    def test_run_id_is_a_primary_key_so_reruns_do_not_duplicate(self):
        run = make_run()
        store.insert_run(self.conn, run)
        store.insert_run(self.conn, make_run(tg_tok_s=8.0))
        rows = store.all_runs(self.conn)
        self.assertEqual(len(rows), 1)
        self.assertAlmostEqual(rows[0]["tg_tok_s"], 8.0)

    def test_filter_by_hardware_class(self):
        store.insert_run(self.conn, make_run())
        store.insert_run(self.conn, make_run(hardware_class="raspberry-pi-5-8gb", run_id="pi"))
        self.assertEqual(len(store.all_runs(self.conn, "laptop-16gb")), 1)
        self.assertEqual(store.classes(self.conn), ["laptop-16gb", "raspberry-pi-5-8gb"])
        self.assertEqual(store.count(self.conn), 2)

    def test_export_import_round_trip(self):
        store.insert_run(self.conn, make_run())
        store.insert_run(self.conn, make_run(context_len=4096, tg_tok_s=6.4, run_id="run-4096"))
        export_path = os.path.join(self.dir.name, "out.json")
        self.assertEqual(store.export_json(self.conn, export_path), 2)

        with open(export_path, encoding="utf-8") as handle:
            payload = json.load(handle)
        self.assertEqual(payload["schema_version"], store.SCHEMA_VERSION)

        other = store.connect(os.path.join(self.dir.name, "second.db"))
        try:
            self.assertEqual(store.import_json(other, export_path), 2)
            self.assertEqual(store.count(other), 2)
        finally:
            other.close()

    def test_import_rejects_rows_without_a_run_id(self):
        bad = os.path.join(self.dir.name, "bad.json")
        with open(bad, "w", encoding="utf-8") as handle:
            json.dump({"runs": [{"model_name": "x", "quant": "Q4_0", "context_len": 2048}]}, handle)
        with self.assertRaises(ValueError):
            store.import_json(self.conn, bad)

    def test_connect_creates_missing_directory(self):
        nested = os.path.join(self.dir.name, "a", "b", "results.db")
        conn = store.connect(nested)
        try:
            self.assertTrue(os.path.exists(nested))
        finally:
            conn.close()


if __name__ == "__main__":
    unittest.main()
