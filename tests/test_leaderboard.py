"""Leaderboard aggregation and HTML rendering."""

import unittest

from llm_fit import leaderboard


def row(**overrides):
    base = {
        "hardware_class": "laptop-16gb",
        "cpu_model": "AMD Ryzen 7 7840U",
        "physical_cores": 8,
        "total_ram_gb": 15.5,
        "device_model": None,
        "gpu": None,
        "model_name": "Llama-3.1-8B-Instruct",
        "params_b": 8.03,
        "quant": "Q4_K_M",
        "context_len": 2048,
        "pp_tok_s": 95.0,
        "tg_tok_s": 7.3,
        "ram_peak_gb": 6.1,
        "threads": 8,
        "synthetic": 0,
    }
    base.update(overrides)
    return base


class AggregateTest(unittest.TestCase):
    def test_keeps_the_fastest_context_per_model_and_quant(self):
        runs = [
            row(context_len=2048, tg_tok_s=7.3),
            row(context_len=4096, tg_tok_s=6.1),
        ]
        blocks = leaderboard.aggregate(runs)
        self.assertEqual(len(blocks[0].rows), 1)
        self.assertEqual(blocks[0].rows[0].context_len, 2048)
        self.assertAlmostEqual(blocks[0].rows[0].tg_tok_s, 7.3)

    def test_usable_threshold_splits_rows(self):
        runs = [
            row(model_name="big", params_b=14.7, tg_tok_s=3.1),
            row(model_name="small", params_b=3.1, tg_tok_s=14.0),
        ]
        blocks = leaderboard.aggregate(runs, min_tg=5.0)
        rows = blocks[0].rows
        self.assertEqual(rows[0].model_name, "small")
        self.assertTrue(rows[0].usable)
        self.assertFalse(rows[1].usable)

    def test_largest_usable_skips_slow_bigger_models(self):
        runs = [
            row(model_name="big", params_b=14.7, tg_tok_s=3.1),
            row(model_name="mid", params_b=8.03, tg_tok_s=7.3),
            row(model_name="small", params_b=3.1, tg_tok_s=14.0),
        ]
        block = leaderboard.aggregate(runs, min_tg=5.0)[0]
        self.assertEqual(block.largest_usable.model_name, "mid")

    def test_rows_sort_by_size_within_the_usable_group(self):
        runs = [
            row(model_name="small", params_b=1.2, tg_tok_s=20.0),
            row(model_name="mid", params_b=3.1, tg_tok_s=14.0),
            row(model_name="big", params_b=14.7, tg_tok_s=2.0),
        ]
        names = [r.model_name for r in leaderboard.aggregate(runs, min_tg=5.0)[0].rows]
        self.assertEqual(names, ["mid", "small", "big"])

    def test_classes_are_separated_and_raspberry_pi_sorts_last(self):
        runs = [
            row(hardware_class="laptop-16gb"),
            row(hardware_class="raspberry-pi-5-8gb", tg_tok_s=2.0),
            row(hardware_class="laptop-8gb", tg_tok_s=4.0),
        ]
        classes = [b.hardware_class for b in leaderboard.aggregate(runs)]
        self.assertEqual(classes, ["laptop-16gb", "laptop-8gb", "raspberry-pi-5-8gb"])

    def test_unknown_class_gets_a_readable_label(self):
        block = leaderboard.aggregate([row(hardware_class="mini-pc-24gb")])[0]
        self.assertEqual(block.label, "mini pc 24gb")

    def test_spec_line_reports_the_machine(self):
        block = leaderboard.aggregate([row()])[0]
        self.assertIn("AMD Ryzen 7 7840U", block.spec)
        self.assertIn("8 cores", block.spec)
        self.assertIn("15.5 GB RAM", block.spec)

    def test_no_runs_gives_no_blocks(self):
        self.assertEqual(leaderboard.aggregate([]), [])


class RenderTest(unittest.TestCase):
    def test_page_is_self_contained(self):
        html = leaderboard.render_html([row()])
        self.assertTrue(html.startswith("<!DOCTYPE html>"))
        self.assertNotIn("http://", html.replace("http://127.0.0.1", ""))
        self.assertNotIn("https://", html)
        self.assertNotIn("<script", html.lower())

    def test_page_names_every_class_and_model(self):
        runs = [
            row(hardware_class="laptop-16gb", model_name="Llama-3.1-8B-Instruct"),
            row(hardware_class="raspberry-pi-5-8gb", model_name="Llama-3.2-1B-Instruct",
                params_b=1.24, tg_tok_s=8.7),
        ]
        html = leaderboard.render_html(runs)
        self.assertIn("16GB laptop", html)
        self.assertIn("Raspberry Pi 5 (8GB)", html)
        self.assertIn("Llama-3.1-8B-Instruct", html)
        self.assertIn("Llama-3.2-1B-Instruct", html)

    def test_threshold_is_shown_and_drives_the_verdict(self):
        html = leaderboard.render_html([row(tg_tok_s=4.0)], min_tg=5.0)
        self.assertIn("too slow", html)
        self.assertIn("No measured run clears", html)
        html = leaderboard.render_html([row(tg_tok_s=4.0)], min_tg=3.0)
        self.assertIn("usable", html)

    def test_synthetic_rows_are_labelled(self):
        html = leaderboard.render_html([row(synthetic=1)])
        self.assertIn("Synthetic data", html)
        self.assertIn("synthetic", html)

    def test_real_rows_have_no_synthetic_banner(self):
        html = leaderboard.render_html([row()])
        self.assertNotIn("Synthetic data", html)

    def test_model_names_are_escaped(self):
        html = leaderboard.render_html([row(model_name='<img src=x onerror="alert(1)">')])
        self.assertNotIn("<img src=x", html)
        self.assertIn("&lt;img", html)

    def test_headline_reports_the_largest_usable_model(self):
        runs = [
            row(model_name="big", params_b=14.7, tg_tok_s=2.0),
            row(model_name="mid", params_b=8.03, tg_tok_s=7.3),
        ]
        html = leaderboard.render_html(runs, min_tg=5.0)
        self.assertIn("Largest model at a usable speed", html)
        self.assertIn('<span class="pick">mid</span>', html)

    def test_missing_numbers_render_as_a_dash(self):
        html = leaderboard.render_html([row(pp_tok_s=None, ram_peak_gb=None)])
        self.assertIn("—", html)

    def test_mobile_rules_are_present(self):
        html = leaderboard.render_html([row()])
        self.assertIn("@media (max-width: 720px)", html)
        self.assertIn('name="viewport"', html)
        self.assertIn("data-label", html)


if __name__ == "__main__":
    unittest.main()
