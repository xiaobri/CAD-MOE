"""Numerical checks for the five-hospital comparison."""
from __future__ import annotations

import unittest
from statistics import mean
from unittest.mock import patch

import numpy as np

from analyze import compare_ranks, model_choice
from recording_sensitivity import bootstrap_ranks, sample
from study import MACRO, SOURCE, Study, ranks, spearman
from transfer import FIVE, SITES, read, verify_schedule


class EstimandTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.study = Study()

    def test_wrong_training_schedule(self) -> None:
        rows = read("training_protocol")
        for field, value in (("seed", "-1"), ("epochs", "20"), ("last_batch", "0")):
            with self.subTest(field=field):
                modified = [dict(rows[0], **{field: value}), *rows[1:]]
                with patch("transfer.read", return_value=modified), self.assertRaises(ValueError):
                    verify_schedule(set(self.study.selected))

    def test_prevalence_transform_reproduces_each_site(self) -> None:
        d = self.study
        for (m, s, view, h), row in d.external.items():
            if view == "record":
                fraction = int(row["positives"]) / int(row["windows"])
                self.assertAlmostEqual(d.transport(m, h, s, fraction), float(row["f1"]), places=12)

    def test_equal_site_and_pooled_f1(self) -> None:
        d = self.study
        for m in d.models:
            totals = []
            for s in FIVE:
                rows = [d.external[m, s, "record", h] for h in SITES]
                macro = sum(float(row["f1"]) for row in rows) / 4
                self.assertAlmostEqual(macro, d.score(m, MACRO, s))
                tp, fp, fn = (sum(int(row[k]) for row in rows) for k in ("tp", "fp", "fn"))
                totals.append(2 * tp / (2 * tp + fp + fn))
            self.assertAlmostEqual(mean(totals), d.weights(m, "pooled"))

    def test_choice_uses_only_other_source_seeds(self) -> None:
        d = self.study
        trials = model_choice(d)
        self.assertEqual(len(trials), 25)
        for trial in trials:
            m, held = trial["selected"], trial["seed"]
            others = set(FIVE) - {held}
            scores = {a: sum(d.score(a, SOURCE, s) for s in others)
                      for a in d.models if d.family[a] == trial["family"]}
            self.assertAlmostEqual(scores[m], max(scores.values()))
            self.assertAlmostEqual(trial["external_f1"], d.score(m, MACRO, held), places=8)

    def test_ranks_and_ties(self) -> None:
        x = dict(a=1, b=1, c=0)
        y = dict(a=0, b=0, c=1)
        self.assertEqual(ranks(x), dict(a=1.5, b=1.5, c=3))
        self.assertEqual(spearman(x, y), -1)
        result = compare_ranks(x, y, dict(a=1, b=1, c=2))
        self.assertEqual(result["within_comparable"], 0)
        self.assertEqual(result["between_reversals"], 2)
        with self.assertRaises(ValueError):
            spearman(x, dict.fromkeys(x, 1))


class RecordingTests(unittest.TestCase):
    def test_top_five_splits_tied_positions(self) -> None:
        rows = bootstrap_ranks("site", list("abcdef"), np.array([[5, 5, 3, 2, 1, 1]]))
        self.assertEqual([r["top1"] for r in rows], [.5, .5, 0, 0, 0, 0])
        self.assertEqual([r["top5"] for r in rows], [1, 1, 1, 1, .5, .5])

    def test_paired_resampling_and_deletion(self) -> None:
        counts = np.array([[1, 0, 0], [0, 3, 1], [0, 2, 0]])
        aligned = np.broadcast_to(counts[:, None, None, :], (3, 2, 5, 3))
        with patch("recording_sensitivity.REPETITIONS", 512):
            obs, draws, deleted, rejected = sample(aligned, np.random.default_rng(2027))
        np.testing.assert_allclose(obs, [2 / 8, 2 / 8])
        np.testing.assert_allclose(deleted[:, 0], [0., .5, 2 / 6])
        np.testing.assert_array_equal(draws[:, 0], draws[:, 1])
        self.assertGreater(rejected, 0)
        self.assertTrue(np.isfinite(draws).all())

    def test_reject_misaligned_labels(self) -> None:
        counts = np.ones((3, 2, 5, 3))
        counts[0, 0, 1, 2] += 1
        with self.assertRaisesRegex(ValueError, "label alignment"):
            sample(counts, np.random.default_rng(2027))
