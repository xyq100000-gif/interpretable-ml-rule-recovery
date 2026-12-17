import unittest
from unittest.mock import patch

import numpy as np

from rule_lab import benchmark
from rule_lab.design import CUTS, DIRECTIONS, N, Sample, Scenario, draw
from rule_lab.folds import folds
from rule_lab.pipeline import fit
from rule_lab.sensitivity import responses


class GenerationTests(unittest.TestCase):
    def test_known_truth_and_matched_widths(self):
        a = draw(Scenario("ordinary", clan_sd=0, score_sd=0), 500)
        b = draw(Scenario("wide", p=512, clan_sd=0, score_sd=0), 500)
        z = a.sample.x[:, a.truth.signals]
        np.testing.assert_array_equal(z, b.sample.x[:, b.truth.signals])
        expected_clan = 2 * (z[:, 0] >= 0) + (z[:, 1] >= 0)
        np.testing.assert_array_equal(a.sample.clan, expected_clan)
        for c in range(4):
            rows = expected_clan == c
            ranks = np.digitize(z[rows, 2 + c], CUTS[c])
            observed = a.sample.rank[rows]
            np.testing.assert_array_equal(observed, ranks if DIRECTIONS[c] == 1 else 2 - ranks)
        np.testing.assert_allclose(a.sample.score, 4 + 7 * z[:, 6] - 3 * z[:, 7])
        np.testing.assert_allclose(a.sample.score, b.sample.score)

    def test_perturb_only_proxy_columns(self):
        control = draw(Scenario("ordinary"), 500)
        copies = draw(Scenario("copies", proxy_rho=1.0), 500)
        np.testing.assert_array_equal(control.sample.x, copies.shifted_x)
        self.assertFalse(np.shares_memory(copies.sample.x, copies.shifted_x))
        for signal, proxy in zip(copies.truth.signals, copies.truth.proxies):
            np.testing.assert_array_equal(copies.sample.x[:, signal], copies.sample.x[:, proxy])
            self.assertEqual(copies.truth.original(proxy), signal)
        self.assertEqual(
            set(np.flatnonzero(np.any(copies.sample.x != copies.shifted_x, axis=0))),
            set(copies.truth.proxies),
        )
        for name in ("clan", "rank", "score"):
            np.testing.assert_array_equal(
                getattr(control.sample, name), getattr(copies.sample, name)
            )

    def test_controls_have_no_structure_targets(self):
        small = draw(Scenario("null", null=True), 501)
        wide = draw(Scenario("wide", p=512, null=True), 501)
        np.testing.assert_array_equal(small.sample.clan, wide.sample.clan)
        self.assertIsNone(small.truth)
        self.assertIsNone(small.sample.rank)
        self.assertIsNone(small.sample.score)
        with self.assertRaises(ValueError):
            fit(small.sample, 0)

    def test_changing_response_law_keeps_the_same_noise(self):
        noisy = draw(Scenario("ordinary"), 501)
        exact = draw(Scenario("exact", score_sd=0), 501)
        residuals = noisy.sample.score - exact.sample.score
        for law, y in responses(noisy).items():
            np.testing.assert_allclose(y - responses(exact)[law], residuals, atol=1e-12)


class EvaluationTests(unittest.TestCase):
    def test_outer_partition_is_the_only_fit_input(self):
        generated = draw(Scenario("control", proxy_rho=0.999), 504)
        sample = generated.sample
        outer = folds(sample.clan, 4, 95)
        with patch.object(benchmark, "fit", wraps=fit) as tracked:
            evaluated = benchmark.assess(sample, outer, 44, generated.truth, generated.shifted_x)
        self.assertEqual(tracked.call_count, 4)
        for (train, valid), call in zip(outer, tracked.call_args_list):
            self.assertFalse(set(train) & set(valid))
            fitted = call.args[0]
            for field in ("x", "clan", "rank", "score"):
                np.testing.assert_array_equal(getattr(fitted, field), getattr(sample, field)[train])
        self.assertEqual(evaluated.cascade["rows"], N)
        self.assertTrue(evaluated.shifted)

    def test_routed_predictions_do_not_require_held_out_labels(self):
        sample = draw(Scenario("control", clan_sd=1), 505).sample
        train, valid = folds(sample.clan, 4, 96)[0]
        model = fit(sample.take(train), 68)
        query = sample.x[valid]
        guess = model.predict(query)
        self.assertNotIn("known", guess)
        np.testing.assert_array_equal(guess["rank"], model.rank.predict(query, guess["clan"]))
        order = np.arange(len(query))[::-1]
        reversed_guess = model.predict(query[order])
        for key in guess:
            np.testing.assert_allclose(guess[key][order], reversed_guess[key], atol=1e-12)

    def test_wrong_route_decomposition(self):
        sample = Sample(np.zeros((5, 1)), np.zeros(5, dtype=int), np.ones(5, dtype=int))
        guess = {
            "clan": np.array([0, 1, 1, 1, 1]),
            "known": np.array([1, 1, 0, 1, 2]),
            "rank": np.array([1, 0, 1, 1, 0]),
        }
        counts = benchmark.cascade_counts(sample, guess)
        self.assertEqual(
            counts,
            {
                "rows": 5,
                "wrong_route": 4,
                "lost": 1,
                "rescued": 1,
                "both_correct": 1,
                "both_wrong": 1,
            },
        )

    def test_malformed_outer_partition_is_rejected(self):
        sample = draw(Scenario("control"), 505).sample
        with self.assertRaises(ValueError):
            benchmark.assess(sample, ((np.arange(N), np.arange(5)),), 0)
