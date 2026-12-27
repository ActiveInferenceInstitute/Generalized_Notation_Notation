"""Exact oracles and counterexamples for the delayed-retry model."""

import unittest
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path
from tempfile import TemporaryDirectory

from check import MODEL, at, independent, optimal, read, refresh, report, scores


class TestEvidence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = report()
        cls.p, cls.q = cls.data["fresh"]

    def test_initial_and_next_report(self):
        self.assertEqual(self.data["first"], (Q(3, 4), Q(1, 4), 0))
        self.assertEqual(self.p, (Q(3, 4), Q(1, 5), Q(1, 20)))
        self.assertEqual(self.q, (Q(3, 4), Q(1, 8), Q(1, 8)))

    def test_word_oracle(self):
        for n, hist in enumerate(independent(self.p, self.q, 5)):
            words = list(product(range(3), repeat=n))
            a, b = (
                [prod((dist[x] for x in word), start=Q(1)) for word in words]
                for dist in (self.p, self.q)
            )
            self.assertEqual(scores(a, b), hist)
            for size in (Q(0), Q(1, 10), Q(1, 2), Q(1)):
                rule = optimal(hist, size)
                accept = [at(rule, x / y) for x, y in zip(a, b, strict=True)]
                self.assertEqual(
                    sum(x * y for x, y in zip(a, accept, strict=True)), rule["power"]
                )
                self.assertEqual(
                    sum(x * y for x, y in zip(b, accept, strict=True)), size
                )

    def test_ties_support_and_endpoints(self):
        h = scores((Q(1), 0, 0), (Q(1, 2), Q(1, 2), 0))
        self.assertEqual(optimal(h, Q(3, 4))["power"], 1)
        self.assertEqual(optimal(h, Q(3, 4))["tie_probability"], Q(1, 2))
        self.assertEqual(optimal(scores(self.p, self.p))["power"], Q(1, 10))
        with self.assertRaises(ValueError):
            scores((1, 0), (0, 1))
        with self.assertRaises(ValueError):
            optimal(h, Q(3, 2))
        with self.assertRaises(ValueError):
            optimal({Q(2): Q(1)})

    def test_block_boundary_and_wrong_design(self):
        b = self.data["blocks"]
        for rule in b.values():
            self.assertEqual(rule["false_positive"], Q(1, 10))
        self.assertLess(b["48"]["power"], b["63"]["power"])
        self.assertLess(b["63"]["power"], Q(9, 10))
        self.assertLess(Q(9, 10), b["64"]["power"])
        self.assertLess(b["64"]["power"] - Q(9, 10), 64 * Q(1, 100000))
        self.assertEqual(
            self.data["replayed64"], dict(false_positive=Q(1, 8), power=Q(1, 5))
        )

    def test_same_reports_different_designs(self):
        four = self.data["four"]
        self.assertEqual(four["held"]["power"], Q(4, 25))
        self.assertEqual(four["hidden"]["power"], Q(89621, 480000))
        self.assertEqual(four["marked"]["power"], Q(482359, 2560000))
        for marked in (False, True):
            for rate, n in [(0, 1), (1, 4)]:
                self.assertEqual(
                    refresh(self.p, self.q, 4, Q(rate), marked),
                    self.data["blocks"][str(n)],
                )

    def test_source_drift(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / MODEL.name
            for old, new in (
                ("0.8", "0.9"),
                ("0.8", "0.8000000000000000001"),
                ("s-A", "s>A"),
                ("A[3,2", "A[2,3"),
                ("D={(1, 0)}", "D={(1, 0)}\nD={(1, 0)}"),
            ):
                with self.subTest(new=new):
                    path.write_text(MODEL.read_text().replace(old, new))
                    with self.assertRaises(ValueError):
                        read(path)
