"""覆盖滑窗边界、UTF-8 字节、缓存坐标和 Golden Run 指标口径。"""
import unittest
from types import SimpleNamespace

import torch
from transformers.models.gpt2.tokenization_gpt2 import bytes_to_unicode

from src.dataset_loader import encode_rows, sampled_spans, sliding_spans
from src.kv_cache import CacheAddress, CacheView
from src.metrics import Counts, kl_divergence, nan_inf_rate, ppl_degradation, token_flip_rate


class ByteTokenizer:
    added_tokens_decoder = {256: SimpleNamespace(content="  ")}

    def __call__(self, text, **kwargs):
        left, right = text.split("  ")
        return {"input_ids": [*left.encode(), 256, *right.encode()]}

    def convert_ids_to_tokens(self, token_id):
        return bytes_to_unicode()[token_id]


class EvaluationTests(unittest.TestCase):
    def test_sliding_windows_cover_each_target_once(self):
        spans = list(sliding_spans(26, 8, 4))
        targets = [index for span in spans for index in range(span.target_start, span.target_stop)]
        self.assertEqual(targets, list(range(1, 26)))
        self.assertTrue(all(span.target_stop - 1 - span.input_start <= 8 for span in spans))
        self.assertEqual(list(sliding_spans(2, 8, 4))[0].target_stop, 2)

    def test_incremental_target_starts_after_first_decode_input(self):
        [span] = sampled_spans(6, prefill=3, steps=2, count=1, seed=42)
        self.assertEqual((span.input_start, span.target_start, span.target_stop), (0, 4, 6))
        with self.assertRaises(ValueError):
            sampled_spans(5, prefill=3, steps=2, count=1, seed=42)

    def test_exact_bpb_spans_with_utf8_fragments_and_added_spaces(self):
        stream = encode_rows(["é  x", "文"], ByteTokenizer())
        self.assertEqual(stream.bytes_in(1, 2), 1)
        self.assertEqual(stream.bytes_in(2, 3), 2)
        self.assertEqual(stream.bytes_in(0, len(stream.ids)), len("é  x\n\n文".encode("utf-8")))

    def test_cache_float_bits_are_read_without_numeric_cast(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            values = torch.ones((1, 1, 2, 4), dtype=dtype)
            values[0, 0, 1, 3] = -1
            cache = CacheView(((values, values.clone()),))
            sign_bit = values.element_size() * 8 - 1
            self.assertEqual(cache.read_bit(CacheAddress(0, "key", 0, 1, 3, sign_bit)), 1)
            self.assertEqual(cache.read_bit(CacheAddress(0, "key", 0, 0, 3, sign_bit)), 0)
            self.assertEqual(cache.describe()["logical_bytes"], 2 * values.numel() * values.element_size())
            with self.assertRaises(IndexError):
                cache.read_bit(CacheAddress(0, "value", 0, 0, 3, sign_bit + 1))

    def test_loss_aggregates_before_exponentiation(self):
        counts = Counts(tokens=2, target_bytes=5, nll_sum=1, logits_elements=10)
        counts += Counts(tokens=3, target_bytes=7, nll_sum=9, logits_elements=15)
        result = counts.summary()
        self.assertEqual(result["nll"], 2)
        self.assertAlmostEqual(result["perplexity"], 7.38905609893)
        self.assertAlmostEqual(result["bits_per_byte"], 1.2022458674)

    def test_fault_comparison_metrics(self):
        logits = torch.tensor([[1.0, 2.0, 3.0]])
        self.assertEqual(kl_divergence(logits, logits).item(), 0.0)
        self.assertGreater(kl_divergence(logits, logits.flip(-1)).item(), 0.0)
        masked = torch.tensor([[1.0, -torch.inf]])
        self.assertEqual(kl_divergence(masked, masked).item(), 0.0)
        self.assertTrue(torch.isinf(kl_divergence(masked, masked.flip(-1))).item())
        self.assertEqual(token_flip_rate(torch.tensor([0, 1]), torch.tensor([0, 2])), 0.5)
        self.assertEqual(ppl_degradation(4, 7), {"absolute": 3, "relative": 0.75})
        self.assertEqual(nan_inf_rate(torch.tensor([1.0, torch.nan, torch.inf, -torch.inf])), 0.75)
