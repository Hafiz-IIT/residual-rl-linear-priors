import unittest
from tabular_residual_rl import RLConfig, evaluate, nominal_action, rollout, train

class TabularResidualRLTests(unittest.TestCase):
    def test_training_is_seed_reproducible(self):
        a = train(seed=11, config=RLConfig(episodes=40, horizon=10, bins=11))
        b = train(seed=11, config=RLConfig(episodes=40, horizon=10, bins=11))
        self.assertEqual(a.q_values, b.q_values)

    def test_residual_is_bounded_and_deterministic(self):
        policy = train(seed=3, config=RLConfig(episodes=60, horizon=12, bins=15))
        first = rollout(policy, 0.7, 0.05, horizon=15)
        second = rollout(policy, 0.7, 0.05, horizon=15)
        self.assertEqual(first, second)
        self.assertTrue(all(abs(a) <= 0.25 for a in first["residuals"]))

    def test_baseline_and_policy_evaluation_are_finite(self):
        policy = train(seed=5, config=RLConfig(episodes=80, horizon=15, bins=21))
        result = evaluate(policy, disturbances=(-0.1, 0.0, 0.1), horizon=20)
        for key in ("baseline_mean_cost", "learned_mean_cost", "relative_cost_change"):
            self.assertTrue(abs(result[key]) < float("inf"))

    def test_rejects_invalid_inputs(self):
        with self.assertRaises(ValueError):
            nominal_action(float("nan"))
        policy = train(seed=1, config=RLConfig(episodes=5, horizon=5, bins=5))
        with self.assertRaises(ValueError):
            rollout(policy, 0.5, 0.5)
    def test_rejects_boolean_and_non_integer_training_dimensions(self):
        for kwargs in ({"episodes": True}, {"horizon": 1.5}, {"bins": False}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                RLConfig(**kwargs)

    def test_rejects_duplicate_or_non_numeric_residual_actions(self):
        with self.assertRaises(ValueError):
            RLConfig(actions=(0.0, 0.0))
        with self.assertRaises(ValueError):
            RLConfig(actions=(0.0, "small"))

    def test_policy_rejects_malformed_q_table(self):
        cfg = RLConfig(episodes=2, horizon=2, bins=3)
        with self.assertRaises(ValueError):
            type(train(config=cfg))(cfg, [[0.0]])

    def test_rollout_requires_integer_horizon(self):
        policy = train(seed=1, config=RLConfig(episodes=5, horizon=5, bins=5))
        with self.assertRaises(ValueError):
            rollout(policy, 0.5, 0.0, horizon=True)


if __name__ == "__main__":
    unittest.main()
