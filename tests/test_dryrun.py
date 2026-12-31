"""The dry-run path: synthetic rows must be flagged, deterministic and plausible."""

import unittest

from llm_fit import dryrun, leaderboard


class SyntheticRunsTest(unittest.TestCase):
    def setUp(self):
        self.runs = dryrun.all_runs()

    def test_every_row_is_flagged_synthetic(self):
        self.assertTrue(self.runs)
        self.assertTrue(all(run.synthetic for run in self.runs))

    def test_every_row_says_where_it_came_from(self):
        self.assertTrue(all(run.tool == "synthetic" for run in self.runs))

    def test_deterministic(self):
        again = dryrun.all_runs()
        self.assertEqual(
            [(r.run_id, r.tg_tok_s) for r in self.runs],
            [(r.run_id, r.tg_tok_s) for r in again],
        )

    def test_run_ids_are_unique(self):
        ids = [run.run_id for run in self.runs]
        self.assertEqual(len(ids), len(set(ids)))

    def test_no_row_exceeds_the_machine_memory(self):
        for run in self.runs:
            self.assertLess(
                run.ram_peak_gb, run.total_ram_gb, f"{run.run_id} would not have loaded"
            )

    def test_bigger_models_are_slower(self):
        laptop = [run for run in self.runs if run.hardware_class == "laptop-16gb"
                  and run.context_len == 2048 and run.quant == "Q4_K_M"]
        by_params = sorted(laptop, key=lambda run: run.params_b)
        speeds = [run.tg_tok_s for run in by_params]
        self.assertEqual(speeds, sorted(speeds, reverse=True))

    def test_longer_context_is_slower(self):
        pairs = {}
        for run in self.runs:
            key = (run.hardware_class, run.model_name, run.quant)
            pairs.setdefault(key, {})[run.context_len] = run.tg_tok_s
        compared = 0
        for speeds in pairs.values():
            if 2048 in speeds and 4096 in speeds:
                self.assertLess(speeds[4096], speeds[2048])
                compared += 1
        self.assertGreater(compared, 0)

    def test_pi_is_slower_than_the_16gb_laptop(self):
        def speed(hw_class, model):
            return next(
                run.tg_tok_s for run in self.runs
                if run.hardware_class == hw_class
                and run.model_name == model
                and run.context_len == 2048
                and run.quant == "Q4_K_M"
            )

        model = "Qwen2.5-3B-Instruct"
        self.assertLess(speed("raspberry-pi-5-8gb", model), speed("laptop-16gb", model))

    def test_an_8gb_laptop_has_no_14b_rows(self):
        big = [run for run in self.runs
               if run.hardware_class == "laptop-8gb" and (run.params_b or 0) > 10]
        self.assertEqual(big, [])

    def test_leaderboard_renders_from_synthetic_runs(self):
        blocks = leaderboard.aggregate([run.to_row() for run in self.runs])
        self.assertEqual(len(blocks), len(dryrun.PROFILES))
        for block in blocks:
            self.assertTrue(block.synthetic)
            self.assertIsNotNone(block.largest_usable, block.hardware_class)

    def test_fits_in_ram_respects_headroom(self):
        self.assertTrue(dryrun.fits_in_ram(5.0, 8.0))
        self.assertFalse(dryrun.fits_in_ram(7.5, 8.0))

    def test_unknown_machine_still_produces_runs(self):
        machine = dryrun.PROFILES[0].hardware
        machine = type(machine)(
            cpu_model="Something Else", physical_cores=4, logical_cores=8,
            total_ram_gb=15.5, available_ram_gb=9.0, machine_kind="desktop",
            device_model=None, gpu=None, gpu_vram_gb=None, os_name="Linux", arch="x86_64",
        )
        runs = dryrun.runs_for_hardware(machine)
        self.assertTrue(runs)
        self.assertTrue(all(run.hardware_class == "desktop-16gb" for run in runs))


if __name__ == "__main__":
    unittest.main()
