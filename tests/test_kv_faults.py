"""验证 BF16 注入位模式、批次隔离和配对指标口径。"""
import unittest

import torch

from experiments.kv_faults import BitFlip, batch_plan, predictions
from scripts.summarize_kv_faults import summarize
from src.kv_cache import CacheAddress, CacheEvent, CacheView


class Bf16FaultTests(unittest.TestCase):
    def test_only_selected_words_change_and_hook_runs_once(self):
        # 模拟非连续缓存，覆盖指数、符号位和相邻序列。
        words = torch.tensor([[[[0x3f80, 0x3f80, 0x3f80, 0x3f80]]]] * 2, dtype=torch.int16)
        keys = words[..., ::2].view(torch.bfloat16)
        values = keys.clone()
        cache = CacheView(((keys, values),))
        inject = BitFlip((
            CacheAddress(0, "key", 0, 0, 0, 14),
            CacheAddress(0, "key", 0, 0, 1, 15, batch=1),
        ))
        inject(CacheEvent("after_prefill", -1, (0, 1)), cache)
        self.assertIsNone(inject.words)
        event = CacheEvent("before_decode", 0, (0, 1))
        inject(event, cache)
        self.assertEqual(inject.words, [(0x3f80, 0x7f80), (0x3f80, 0xbf80)])
        self.assertEqual(words[0, 0, 0].tolist(), [0x7f80, 0x3f80, 0x3f80, 0x3f80])
        self.assertTrue(torch.equal(values, torch.ones_like(values)))
        inject(CacheEvent("before_decode", 1, (0, 1)), cache)
        with self.assertRaises(RuntimeError):
            inject(event, cache)

    def test_partial_confirmation_batch(self):
        ids, valid, variants = list(batch_plan("confirm", 5, 4, 6, [(0, "key", 14)]))[-1]
        self.assertEqual((ids, valid, variants), ((4, 4, 4, 4), 1, [(0, "key", (14,) * 4)]))

    def test_invalid_step_and_pairwise_denominators(self):
        logits = torch.zeros((1, 2, 5), dtype=torch.bfloat16)
        logits[0, 1, 0] = torch.nan
        result = predictions(logits, torch.tensor([[0, 0]]))[0]
        self.assertIsNone(result["nll"][1])
        self.assertIsNone(result["top1"][1])
        clean = {"target_ids": [1, 2, 3], "top1": [1, 1, 3], "nll": [1, 2, 3]}
        fault = {"sample": 0, "top1": [0, 2, None], "nll": [2, 1, None],
                 "before_word": 0x3f80, "after_word": 0x7f80, "bit": 14}
        summary = summarize([(clean, fault)], 0, 42)
        self.assertEqual(summary["valid_pairs"], 2)
        self.assertEqual(summary["invalid_trials"], 1)
        self.assertEqual(summary["invalid_cache_elements_after"], 1)
        self.assertEqual(summary["top1_flip_rate"], 1)
        self.assertEqual(summary["error_delta"], 0)
        self.assertEqual(summary["mean_delta_nll"], 0)
