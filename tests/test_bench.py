"""Benchmark plumbing that can be tested without a model: output parsing,
binary lookup and the RAM sampler."""

import json
import os
import subprocess
import sys
import unittest

from llm_fit import bench

LLAMA_BENCH_JSON = json.dumps([
    {
        "build_commit": "b4123",
        "build_number": 4123,
        "model_filename": "/models/Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "model_size": 5284823040,
        "model_n_params": "8.03 B",
        "n_threads": 8,
        "test": "pp512",
        "n_prompt": 512,
        "n_gen": 0,
        "avg_ts": 95.31,
        "stddev_ts": 1.42,
    },
    {
        "build_commit": "b4123",
        "model_filename": "/models/Llama-3.1-8B-Instruct-Q4_K_M.gguf",
        "test": "tg128",
        "n_prompt": 0,
        "n_gen": 128,
        "avg_ts": 7.31,
        "stddev_ts": 0.08,
    },
])


class ParseLlamaBenchTest(unittest.TestCase):
    def test_reads_prompt_and_generation_speed(self):
        parsed = bench.parse_llama_bench(LLAMA_BENCH_JSON)
        self.assertAlmostEqual(parsed["pp_tok_s"], 95.31)
        self.assertAlmostEqual(parsed["tg_tok_s"], 7.31)

    def test_reads_build_and_file_size(self):
        parsed = bench.parse_llama_bench(LLAMA_BENCH_JSON)
        self.assertEqual(parsed["tool_version"], "b4123")
        self.assertAlmostEqual(parsed["file_size_gb"], 4.92, places=2)

    def test_single_object_payload_is_accepted(self):
        one = json.loads(LLAMA_BENCH_JSON)[1]
        parsed = bench.parse_llama_bench(json.dumps(one))
        self.assertAlmostEqual(parsed["tg_tok_s"], 7.31)
        self.assertIsNone(parsed["pp_tok_s"])

    def test_missing_timing_stays_none(self):
        parsed = bench.parse_llama_bench(json.dumps([{"test": "tg128"}]))
        self.assertIsNone(parsed["tg_tok_s"])


class FindBinaryTest(unittest.TestCase):
    def test_missing_binary_returns_none(self):
        os.environ.pop("LLM_FIT_TEST_MISSING", None)
        self.assertIsNone(bench.find_binary("definitely-not-a-real-binary", "LLM_FIT_TEST_MISSING"))

    def test_env_override_is_used(self):
        os.environ["LLM_FIT_TEST_PYTHON"] = sys.executable
        try:
            self.assertEqual(bench.find_binary("nope", "LLM_FIT_TEST_PYTHON"), sys.executable)
        finally:
            del os.environ["LLM_FIT_TEST_PYTHON"]

    def test_bad_env_override_is_an_error_not_a_fallback(self):
        os.environ["LLM_FIT_TEST_BAD"] = "/nonexistent/llama-bench"
        try:
            with self.assertRaises(FileNotFoundError):
                bench.find_binary("llama-bench", "LLM_FIT_TEST_BAD")
        finally:
            del os.environ["LLM_FIT_TEST_BAD"]


class PeakRSSTest(unittest.TestCase):
    def test_samples_the_peak_of_a_child(self):
        process = subprocess.Popen(
            [sys.executable, "-c",
             "import time; blob = bytearray(80 * 1024 * 1024); time.sleep(1.2)"]
        )
        try:
            with bench.PeakRSS(process.pid, interval=0.05) as monitor:
                process.wait(timeout=20)
        finally:
            process.kill()
        self.assertIsNotNone(monitor.gib)
        self.assertGreater(monitor.gib, 0.05)
        self.assertLess(monitor.gib, 1.0)

    def test_missing_process_reports_nothing(self):
        with bench.PeakRSS(pid=999999, interval=0.01) as monitor:
            pass
        self.assertIsNone(monitor.gib)


if __name__ == "__main__":
    unittest.main()
