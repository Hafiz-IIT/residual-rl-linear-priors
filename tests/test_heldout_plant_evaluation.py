import unittest

from evaluate_heldout_plants import run_heldout_evaluation
from tabular_residual_rl import RLConfig


class HeldoutPlantEvaluationTests(unittest.TestCase):
    def test_three_controller_comparison_uses_heldout_coefficients_and_initial_states(self):
        cfg = RLConfig(episodes=20, horizon=8, bins=11)
        result = run_heldout_evaluation(
            seeds=[1, 3, 5],
            config=cfg,
            heldout_plant_decays=(0.82, 0.94),
            initial_states=(-1.2, 1.2),
            disturbances=(-0.1, 0.1),
            horizon=12,
        )
        self.assertEqual(result["protocol"]["training_plant_decay"], 0.9)
        self.assertEqual(result["protocol"]["heldout_plant_decays"], [0.82, 0.94])
        self.assertEqual(set(result["summary"]["0.82"]), {
            "nominal_only", "fixed_residual", "learned_tabular_residual"
        })
        self.assertEqual(result["summary"]["0.82"]["learned_tabular_residual"]["mean_cost"]["n_seeds"], 3)
        self.assertEqual(result["summary"]["0.82"]["learned_tabular_residual"]["mean_condition_count"], 4.0)
        self.assertIn("learned_tabular_residual_minus_fixed_residual", result["paired_summary"]["0.94"])
        self.assertIn("common_lqr_cost_q1_r0_1", result["summary"]["0.82"]["learned_tabular_residual"])
        self.assertIn("common_lqr_cost_difference", result["paired_summary"]["0.94"]["learned_tabular_residual"])

    def test_heldout_design_rejects_training_coefficient_and_in_domain_only_initials(self):
        cfg = RLConfig(episodes=5, horizon=3, bins=7)
        with self.assertRaisesRegex(ValueError, "unseen"):
            run_heldout_evaluation(
                seeds=[1, 2], config=cfg, heldout_plant_decays=(0.9,),
                initial_states=(-1.2, 1.2), disturbances=(0.0,), horizon=3,
            )
        with self.assertRaisesRegex(ValueError, "outside training support"):
            run_heldout_evaluation(
                seeds=[1, 2], config=cfg, heldout_plant_decays=(0.82,),
                initial_states=(-0.8, 0.8), disturbances=(0.0,), horizon=3,
            )

    def test_heldout_evaluation_is_reproducible(self):
        cfg = RLConfig(episodes=15, horizon=6, bins=9)
        kwargs = dict(
            seeds=[2, 4], config=cfg, heldout_plant_decays=(0.84,),
            initial_states=(-1.1, 1.1), disturbances=(0.0,), horizon=8,
        )
        self.assertEqual(run_heldout_evaluation(**kwargs), run_heldout_evaluation(**kwargs))


if __name__ == "__main__":
    unittest.main()
