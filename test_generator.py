"""Check the saved Week 2 run independently of the notebook."""

import csv
import json
import math
import unittest
from pathlib import Path

import numpy as np

from generate import generate


ROOT = Path(__file__).resolve().parent


def read_rows(filename):
    with (ROOT / "results" / filename).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


class NameGeneratorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = json.loads((ROOT / "model/bigram.json").read_text(encoding="utf-8"))
        cls.vocab = cls.model["vocabulary"]
        cls.probs = cls.model["probabilities"]
        raw = (ROOT / "data/first_names.txt").read_text(encoding="ascii").splitlines()
        cls.names = sorted({s.strip().lower() for s in raw if s.strip().isalpha()})
        np.random.default_rng(42).shuffle(cls.names)
        cls.train = cls.names[:4646]
        cls.valid = cls.names[4646:]

    def test_probability_rows(self):
        self.assertEqual(self.vocab, ".abcdefghijklmnopqrstuvwxyz")
        self.assertEqual(len(self.probs), 27)
        for row in self.probs:
            self.assertEqual(len(row), 27)
            self.assertTrue(all(0 < p < 1 for p in row))
            self.assertAlmostEqual(sum(row), 1.0)

    def test_split_and_pair_counts(self):
        self.assertEqual((len(self.train), len(self.valid)), (4646, 517))
        self.assertTrue(set(self.train).isdisjoint(self.valid))
        self.assertEqual(sum(len(s) + 1 for s in self.train), 32499)
        self.assertEqual(sum(len(s) + 1 for s in self.valid), 3623)

    def test_losses_against_saved_model(self):
        history = read_rows("losses.csv")
        self.assertEqual([int(r["epoch"]) for r in history], list(range(501)))
        for words, column in [(self.train, "train_loss"), (self.valid, "validation_loss")]:
            # Score each pair directly, without using the notebook's count matrix.
            errors = [
                -math.log(self.probs[self.vocab.index(a)][self.vocab.index(b)])
                for word in words
                for a, b in zip("." + word, word + ".")
            ]
            self.assertAlmostEqual(float(history[0][column]), math.log(27), places=7)
            final_loss = math.fsum(errors) / len(errors)
            self.assertAlmostEqual(final_loss, float(history[-1][column]), places=7)
            self.assertLess(final_loss, math.log(27))

    def test_reproduce_all_ten_comparisons(self):
        uniform = {"vocabulary": self.vocab, "probabilities": [[1 / 27] * 27 for _ in range(27)]}
        samples = read_rows("samples.csv")
        self.assertEqual(len(samples), 10)
        for row in samples:
            starter, seed = row["starter"], int(row["seed"])
            self.assertEqual(generate(uniform, starter, seed), row["before_training"])
            name = generate(self.model, starter, seed)
            self.assertEqual(name, row["after_training"])
            self.assertEqual(name.lower() in self.names, row["in_dataset"] == "yes")

    def test_prefix_and_length_rules(self):
        for starter in ("a", "ha", "Ma", "Hari", "ABCDEFGHi"):
            for seed in range(30):
                name = generate(self.model, starter, seed)
                self.assertTrue(name.lower().startswith(starter.lower()))
                self.assertTrue(max(4, len(starter) + 1) <= len(name) <= 10)

    def test_invalid_starters(self):
        for value in ("", "Ha!", ".a", "123", "A B", "abcdefghij", "é"):
            with self.assertRaises(ValueError):
                generate(self.model, value)


if __name__ == "__main__":
    unittest.main()
