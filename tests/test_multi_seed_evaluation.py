import unittest

from tabular_residual_rl import RLConfig, evaluate_seeds


class MultiSeedEvaluationTests(unittest.TestCase):
    def test_paired_seed_evaluation_reports_interval_and_per_seed_rows(self):
        cfg = RLConfig(episodes=30, horizon=8, bins=11)
        result = evaluate_seeds(
            [3, 7, 11], config=cfg, disturbances=(-0.1, 0.0, 0.1), horizon=12
        )
        self.assertEqual(result["seed_count"], 3)
        self.assertEqual(len(result["per_seed"]), 3)
        self.assertEqual(len(result["paired_cost_delta_95pct_t_interval"]), 2)
        self.assertGreaterEqual(result["learned_policy_win_rate_across_seeds"], 0.0)
        self.assertLessEqual(result["learned_policy_win_rate_across_seeds"], 1.0)

    def test_seed_evaluation_is_reproducible(self):
        cfg = RLConfig(episodes=20, horizon=6, bins=9)
        a = evaluate_seeds([2, 4], config=cfg, disturbances=(0.0,), horizon=8)
        b = evaluate_seeds([2, 4], config=cfg, disturbances=(0.0,), horizon=8)
        self.assertEqual(a, b)

    def test_large_seed_count_uses_finite_sample_t_critical_value(self):
        cfg = RLConfig(episodes=2, horizon=2, bins=3)
        result = evaluate_seeds(
            list(range(40)), config=cfg, disturbances=(0.0,), horizon=2
        )
        self.assertEqual(result["degrees_of_freedom"], 39)
        self.assertGreater(result["t_critical_975"], 1.96)

    def test_requires_two_unique_integer_seeds(self):
        for seeds in ([1], [1, 1], [True, 2]):
            with self.subTest(seeds=seeds), self.assertRaises(ValueError):
                evaluate_seeds(seeds, config=RLConfig(episodes=2, horizon=2, bins=3))


if __name__ == "__main__":
    unittest.main()
