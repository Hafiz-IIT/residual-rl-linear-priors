import unittest

from residual_controller import Config, baseline, control, residual, rollout


class ResidualTests(unittest.TestCase):
    def test_residual_changes_action(self):
        self.assertNotEqual(baseline(1.0), control(1.0))

    def test_rollout_is_deterministic(self):
        self.assertEqual(rollout(1.0), rollout(1.0))

    def test_residual_is_bounded_for_large_state(self):
        self.assertEqual(residual(1e100, weight=1e100, limit=0.25), -0.25)

    def test_control_respects_action_limit(self):
        config = Config(action_limit=0.4)
        self.assertEqual(control(100.0, config), -0.4)
        self.assertEqual(control(-100.0, config), 0.4)

    def test_zero_step_rollout_contains_only_initial_state(self):
        result = rollout(2.0, steps=0)
        self.assertEqual(result["states"], [2.0])
        self.assertEqual(result["actions"], [])
        self.assertEqual(result["costs"], [])

    def test_invalid_config_limits_are_rejected(self):
        for kwargs in ({"residual_limit": -1}, {"action_limit": 0}, {"damping": -0.1}, {"damping": 1.1}):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                Config(**kwargs)

    def test_non_finite_config_is_rejected(self):
        with self.assertRaises(ValueError):
            Config(baseline_gain=float("nan"))

    def test_boolean_state_and_step_count_are_rejected(self):
        with self.assertRaises(ValueError):
            baseline(True)
        with self.assertRaises(ValueError):
            rollout(1.0, steps=True)

    def test_rollout_rejects_non_finite_initial_state(self):
        with self.assertRaises(ValueError):
            rollout(float("inf"))


if __name__ == "__main__":
    unittest.main()
