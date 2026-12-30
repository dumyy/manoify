"""Exercise the observer without licensed geometry."""

import json
import unittest
from pathlib import Path

import torch

from manoify import Skeleton, fit


class TraceTests(unittest.TestCase):
    def test_observer_matches_plain_fit(self):
        path = Path(__file__).resolve().parents[1] / "examples" / "hand.json"
        sample = json.loads(path.read_bytes())
        args = (Skeleton(sample["side"]), sample["points"], sample["camera"])
        records = []

        def observe(step, *values):
            self.assertEqual(step, len(records))
            self.assertTrue(all(not t.requires_grad for t in values))
            records.append([v.clone() for v in values])

        plain = fit(*args, steps=5)
        traced = fit(*args, steps=5, on_iteration=observe)
        self.assertEqual(len(records), 6)
        for key, value in plain.items():
            torch.testing.assert_close(value, traced[key], rtol=0, atol=0)
        cost, pose, shape, rotation, translation = records[-1]
        self.assertEqual(len(cost), 2)
        winner = cost.argmin()
        for name, candidate in zip(
            ("pose", "shape", "rotation", "translation_m"),
            (pose, shape, rotation, translation),
            strict=True,
        ):
            torch.testing.assert_close(plain[name][0], candidate[winner])
