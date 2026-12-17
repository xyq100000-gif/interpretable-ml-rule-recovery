"""Independent numerical checks and training-partition instrumentation."""

import itertools
import unittest
from unittest.mock import patch

import numpy as np
from sklearn.linear_model import Ridge

from rule_lab import clan, formula
from rule_lab.design import Scenario, draw
from rule_lab.folds import folds
from rule_lab.rank import fit_rule


class ClassifierTests(unittest.TestCase):
    def test_vote_order(self):
        x = np.array([[-2.0], [1.0], [2.0], [-3.0]])
        y = np.array([0, 1, 1, 0])
        # At k=4, each class gets two votes but class 1 has the shorter distances.
        out = clan.votes(x, y, np.array([[0.0]]), (1, 4))
        np.testing.assert_array_equal(out, [[1, 1]])
        tie = clan.votes(np.array([[-1.0], [1.0]]), np.array([3, 2]), np.array([[0.0]]), (2,))
        np.testing.assert_array_equal(tie, [[2]])

    def test_guard_skips_a_copy(self):
        a = np.tile([-1.0, -1.0, 1.0, 1.0], 10)
        b = np.tile([-1.0, 1.0, -1.0, 1.0], 10)
        x = np.column_stack([a, a, b, np.zeros(len(a))])
        y = np.tile(np.arange(4), 10)
        self.assertEqual(clan.select_pair(x, y, False), (0, 1))
        self.assertEqual(clan.select_pair(x, y, True), (0, 2))
        self.assertTrue(np.isfinite(clan.Scale.fit(x).apply(x)).all())

    def test_selection_and_scaling_repeat_inside_each_inner_fold(self):
        data = draw(Scenario("control"), 501).sample
        inner = folds(data.clan, 3, 321)
        expected = [data.take(i) for i, _ in inner] + [data]
        original = clan.select_pair
        with (
            patch.object(clan, "select_pair", wraps=original) as screen,
            patch.object(clan.Scale, "fit", wraps=clan.Scale.fit) as scale,
        ):
            clan.fit_clan(data.x, data.clan, inner, guard=True)
        self.assertEqual(screen.call_count, len(expected))
        self.assertEqual(scale.call_count, len(expected))
        for sample, selected, scaled in zip(expected, screen.call_args_list, scale.call_args_list):
            np.testing.assert_array_equal(selected.args[0], sample.x)
            np.testing.assert_array_equal(selected.args[1], sample.clan)
            pair = original(sample.x, sample.clan, True)
            np.testing.assert_array_equal(scaled.args[0], sample.x[:, pair])


def brute_best(x, y):
    best = -1
    for values in x.T:
        levels = np.unique(values)
        choices = (levels[1:] + levels[:-1]) / 2
        for a, b in itertools.combinations(choices, 2):
            levels_predicted = (values >= a).astype(int) + (values >= b).astype(int)
            best = max(best, (levels_predicted == y).sum(), (2 - levels_predicted == y).sum())
    return best if best >= 0 else np.bincount(y).max()


class RankTests(unittest.TestCase):
    def test_optimiser_matches_exhaustive_search_with_ties(self):
        rng = np.random.default_rng(511)
        for n in [3, 5, 9, 13]:
            for _ in range(25):
                x = rng.integers(0, 6, (n, 4)).astype(float)
                y = rng.integers(0, 3, n)
                rule = fit_rule(x, y)
                self.assertEqual((rule.predict(x) == y).sum(), brute_best(x, y))

    def test_descending_thresholds_include_the_boundary(self):
        x = np.arange(6.0)[:, None]
        y = np.array([2, 2, 1, 1, 0, 0])
        rule = fit_rule(x, y)
        self.assertEqual(rule.direction, -1)
        self.assertEqual(rule.cuts, (1.5, 3.5))
        np.testing.assert_array_equal(rule.predict(np.array([[1.4], [1.5], [3.5]])), [2, 1, 0])

    def test_no_two_valid_cuts(self):
        x = np.zeros((4, 2))
        rule = fit_rule(x, np.array([1, 1, 0, 2]))
        np.testing.assert_array_equal(rule.predict(x), np.ones(4))


class FormulaTests(unittest.TestCase):
    def test_exact_integer_formula_and_copies(self):
        rng = np.random.default_rng(513)
        x = rng.standard_normal((120, 6))
        x[:, 5] = x[:, 1]
        y = -6 + 4 * x[:, 1] - 3 * x[:, 3]
        inner = folds(np.arange(len(y)) % 4, 3, 8)
        rules = formula.fit_formula(x, y, inner)
        self.assertEqual(rules.integer.intercept, -6)
        self.assertEqual(rules.integer.columns, (1, 3))
        self.assertEqual(rules.integer.slopes, (4, -3))
        self.assertEqual(rules.cap, 2)
        np.testing.assert_allclose(rules.integer.predict(x), y, atol=1e-12)

    def test_intercept_only_with_constant_predictors(self):
        x = np.ones((12, 3))
        y = np.full(12, 7.3)
        for rule in formula.integer_path(x, y):
            self.assertEqual(rule.columns, ())
            self.assertEqual(rule.intercept, 7)

    def test_ridge_agrees_with_sklearn_on_both_sides_of_n(self):
        rng = np.random.default_rng(514)
        for p in (6, 60):
            x = rng.standard_normal((35, p))
            test = rng.standard_normal((10, p))
            y = rng.standard_normal(len(x))
            z = (x - x.mean(axis=0)) / x.std(axis=0)
            q = (test - x.mean(axis=0)) / x.std(axis=0)
            for rule in formula.ridge_path(x, y):
                reference = Ridge(alpha=rule.penalty, solver="svd").fit(z, y)
                np.testing.assert_allclose(rule.predict(test), reference.predict(q), atol=1e-10)

    def test_each_shortlist_and_ridge_fit_uses_only_training_rows(self):
        sample = draw(Scenario("control"), 502).sample
        inner = folds(sample.clan, 3, 300)
        expected = [sample.take(i) for i, _ in inner] + [sample]
        with (
            patch.object(formula, "shortlist", wraps=formula.shortlist) as screens,
            patch.object(formula, "ridge_path", wraps=formula.ridge_path) as ridge,
        ):
            formula.fit_formula(sample.x, sample.score, inner)
        for log in (screens, ridge):
            self.assertEqual(log.call_count, len(expected))
            for rows, call in zip(expected, log.call_args_list):
                np.testing.assert_array_equal(call.args[0], rows.x)
                np.testing.assert_array_equal(call.args[1], rows.score)
