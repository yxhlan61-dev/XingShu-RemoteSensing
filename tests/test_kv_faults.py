"""验证码字映射与配对指标，覆盖非有限输出和 PPL 汇总。"""
import math
import unittest

import numpy as np
import torch

from experiments.kv_faults import conditions, score
from scripts.summarize_kv_faults import summarize
from src.storage_faults import StoredWord, flip_storage


class Bf16StorageTests(unittest.TestCase):
    def test_bit_positions_recover_exact_patterns(self):
        original = torch.tensor([0, 0x3f80, -0x4080, 0x7fc1, -1], dtype=torch.int16)
        for bit in range(16):
            fault, repaired = flip_storage(original, bit, encoded=True)
            changed = (fault.int() ^ original.int()) & 0xffff
            self.assertTrue(bool(changed.eq(1 << bit).all()))
            self.assertTrue(torch.equal(original, repaired))

    def test_check_bits_and_double_fault_detection(self):
        original = torch.tensor([0x3f80], dtype=torch.int16)
        for bit in range(22):
            stored = StoredWord.encode(original, "secded")
            stored.word ^= 1 << bit
            decoded, corrected = stored.decode()
            self.assertTrue(torch.equal(decoded, original))
            self.assertTrue(bool(corrected.all()))
        stored = StoredWord.encode(original, "secded")
        stored.word ^= 3
        with self.assertRaises(ValueError):
            stored.decode()

    def test_schedule_covers_all_controls(self):
        matrix = conditions(6)
        self.assertEqual(len(matrix), 120)
        self.assertEqual({event for kind, layer, bit, event in matrix
                          if kind == "weight" and layer == 2 and bit == 13}, {2, 64, 128, 144})
        self.assertEqual({layer for kind, layer, bit, event in matrix
                          if kind == "key" and bit == 6 and event == 144}, set(range(6)))

    def test_score_masks_the_same_position_for_all_metrics(self):
        clean = torch.tensor([[[2., 0.], [8., 0.]]])
        fault = torch.tensor([[[0., 2.], [float("nan"), 0.]]])
        rows = score(clean, fault, torch.tensor([[0, 0]]))
        row = rows[0]
        self.assertEqual((row["valid"], row["total"], row["top1_changes"]), (1, 2, 1))
        self.assertAlmostEqual(row["delta_nll_sum"], 2., places=6)
        self.assertAlmostEqual(row["kl_sum"], 2 * math.tanh(1), places=6)
        report = summarize([{"common": rows}], "common", np.zeros((1, 1), dtype=int))
        self.assertEqual(report["invalid"], 1)
        self.assertAlmostEqual(report["ppl_relative_pct"], 100 * math.expm1(2), places=4)

    def test_completely_invalid_condition_is_missing(self):
        test_row = {"valid": 0, "total": 1, "kl_sum": 0, "top1_changes": 0, "delta_nll_sum": 0}
        report = summarize([{"common": [test_row]}], "common", np.zeros((1, 1), dtype=int))
        self.assertEqual(report["invalid"], 1)
        self.assertIsNone(report["kl"])
        self.assertIsNone(report["ppl_relative_pct"])
