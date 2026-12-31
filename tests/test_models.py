"""Model metadata inference from GGUF filenames."""

import unittest

from llm_fit import models


class InferTest(unittest.TestCase):
    def test_reads_params_and_quant(self):
        meta = models.infer("/models/Mistral-7B-Instruct-v0.3-Q4_K_M.gguf")
        self.assertEqual(meta.name, "Mistral-7B-Instruct-v0.3-Q4_K_M")
        self.assertEqual(meta.params_b, 7.0)
        self.assertEqual(meta.quant, "Q4_K_M")

    def test_prefers_the_longest_quant_name(self):
        self.assertEqual(models.infer("Qwen2.5-3B-Q4_K_S.gguf").quant, "Q4_K_S")
        self.assertEqual(models.infer("Llama-3.2-1B-Q8_0.gguf").quant, "Q8_0")

    def test_decimal_params(self):
        self.assertAlmostEqual(models.infer("qwen2.5-0.5b-instruct-q4_k_m.gguf").params_b, 0.5)

    def test_unknown_quant_is_labelled_not_guessed(self):
        self.assertEqual(models.infer("my-model.gguf").quant, "UNKNOWN")

    def test_overrides_win(self):
        meta = models.infer("weird-name.gguf", params_b=14.7, quant="Q5_K_M")
        self.assertEqual(meta.params_b, 14.7)
        self.assertEqual(meta.quant, "Q5_K_M")

    def test_ignores_impossible_parameter_counts(self):
        # "2024B" in a date-like token should not be read as 2024 billion params.
        self.assertIsNone(models.infer("model-2024b-release.gguf").params_b)

    def test_to_dict(self):
        data = models.infer("Llama-3.1-8B-Instruct-Q4_K_M.gguf").to_dict()
        self.assertEqual(data, {"name": "Llama-3.1-8B-Instruct-Q4_K_M", "params_b": 8.0,
                                "quant": "Q4_K_M"})


if __name__ == "__main__":
    unittest.main()
