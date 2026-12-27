"""Held-out plant-coefficient and initial-state evaluation.

The tabular residual is trained only on the nominal plant coefficient and
initial states sampled from [-1, 1]. Evaluation uses unseen plant coefficients
and initial states outside that training interval. Three matched controllers
are compared: nominal-only, fixed cubic residual, and learned tabular residual.
"""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
import math
import statistics
from pathlib import Path

from residual_controller import residual as fixed_residual
from tabular_residual_rl import RLConfig, nominal_action, rollout, train


T_CRIT_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


class FixedResidualPolicy:
    def __init__(self, config: RLConfig, weight: float = 0.1, limit: float = 0.25):
        self.config = config
        self.weight = weight
        self.limit = limit

    def action(self, state: float) -> float:
        return fixed_residual(state, weight=self.weight, limit=self.limit)


def _common_lqr_cost(result: dict, config: RLConfig) -> float:
    states = result["states"]
    residuals = result["residuals"]
    if len(residuals) != len(states) - 1:
        raise ValueError("rollout state and residual lengths are inconsistent")
    return sum(
        states[index] ** 2
        + 0.1 * (nominal_action(states[index], config.nominal_gain) + residuals[index]) ** 2
        for index in range(len(residuals))
    )


def _summary(values: list[float]) -> dict:
    mean = statistics.mean(values)
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    df = len(values) - 1
    critical = T_CRIT_975.get(df, 1.96)
    margin = critical * sd / math.sqrt(len(values)) if len(values) > 1 else 0.0
    return {
        "n_seeds": len(values),
        "mean": mean,
        "seed_sd": sd,
        "ci95_student_t_across_seeds": [mean - margin, mean + margin],
    }


def run_heldout_evaluation(
    seeds=range(10),
    *,
    config: RLConfig | None = None,
    heldout_plant_decays=(0.82, 0.94, 0.98),
    initial_states=(-1.4, -1.2, 1.2, 1.4),
    disturbances=(-0.12, -0.06, 0.0, 0.06, 0.12),
    horizon=60,
) -> dict:
    seed_list = list(seeds)
    cfg = config or RLConfig()
    decays = list(heldout_plant_decays)
    initials = list(initial_states)
    ds = list(disturbances)
    if len(seed_list) < 2 or len(set(seed_list)) != len(seed_list):
        raise ValueError("at least two unique training seeds are required")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seed_list):
        raise ValueError("training seeds must be integers")
    if not decays or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in decays):
        raise ValueError("held-out plant decays must be finite numbers")
    if len(set(decays)) != len(decays) or any(x == cfg.plant_decay for x in decays):
        raise ValueError("held-out plant decays must be unique and unseen during training")
    if not initials or any(isinstance(x, bool) or not isinstance(x, (int, float)) or not math.isfinite(x) for x in initials):
        raise ValueError("initial_states must be finite numbers")
    if not any(abs(x) > 1.0 for x in initials):
        raise ValueError("held-out initial states must include values outside training support [-1, 1]")
    if not ds:
        raise ValueError("at least one held-out disturbance is required")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon < 1:
        raise ValueError("horizon must be a positive integer")

    methods = ("nominal_only", "fixed_residual", "learned_tabular_residual")
    per_seed = []
    paired = []
    for seed in seed_list:
        learned = train(seed=seed, config=cfg)
        fixed = FixedResidualPolicy(cfg)
        for decay in decays:
            eval_cfg = replace(cfg, plant_decay=float(decay))
            observations = {method: [] for method in methods}
            for initial in initials:
                for disturbance in ds:
                    policies = {
                        "nominal_only": None,
                        "fixed_residual": fixed,
                        "learned_tabular_residual": learned,
                    }
                    for method, policy in policies.items():
                        result = rollout(
                            policy, initial, disturbance, horizon=horizon, config=eval_cfg
                        )
                        observations[method].append({
                            "mean_cost": result["mean_cost"],
                            "common_lqr_cost_q1_r0_1": _common_lqr_cost(result, cfg),
                            "terminal_abs_state": result["terminal_abs_state"],
                            "peak_abs_state": max(abs(x) for x in result["states"]),
                            "mean_abs_state": sum(abs(x) for x in result["states"][1:]) / horizon,
                            "max_abs_residual": max((abs(x) for x in result["residuals"]), default=0.0),
                        })
            means = {}
            for method in methods:
                rows = observations[method]
                means[method] = {
                    metric: statistics.mean(row[metric] for row in rows)
                    for metric in rows[0]
                }
                per_seed.append({
                    "seed": seed,
                    "heldout_plant_decay": decay,
                    "method": method,
                    "condition_count": len(rows),
                    **means[method],
                })
            for method in ("fixed_residual", "learned_tabular_residual"):
                paired.append({
                    "seed": seed,
                    "heldout_plant_decay": decay,
                    "method_minus_nominal": method,
                    "mean_cost_difference": means[method]["mean_cost"] - means["nominal_only"]["mean_cost"],
                    "common_lqr_cost_difference": means[method]["common_lqr_cost_q1_r0_1"] - means["nominal_only"]["common_lqr_cost_q1_r0_1"],
                    "mean_terminal_abs_state_difference": means[method]["terminal_abs_state"] - means["nominal_only"]["terminal_abs_state"],
                })
            paired.append({
                "seed": seed,
                "heldout_plant_decay": decay,
                "method_minus_nominal": "learned_tabular_residual_minus_fixed_residual",
                "mean_cost_difference": means["learned_tabular_residual"]["mean_cost"] - means["fixed_residual"]["mean_cost"],
                "common_lqr_cost_difference": means["learned_tabular_residual"]["common_lqr_cost_q1_r0_1"] - means["fixed_residual"]["common_lqr_cost_q1_r0_1"],
                "mean_terminal_abs_state_difference": means["learned_tabular_residual"]["terminal_abs_state"] - means["fixed_residual"]["terminal_abs_state"],
            })

    summary = {}
    paired_summary = {}
    for decay in decays:
        summary[str(decay)] = {}
        for method in methods:
            rows = [x for x in per_seed if x["heldout_plant_decay"] == decay and x["method"] == method]
            summary[str(decay)][method] = {
                metric: _summary([row[metric] for row in rows])
                for metric in ("mean_cost", "common_lqr_cost_q1_r0_1", "terminal_abs_state", "peak_abs_state", "mean_abs_state", "max_abs_residual")
            }
            summary[str(decay)][method]["mean_condition_count"] = statistics.mean([row["condition_count"] for row in rows])
        paired_summary[str(decay)] = {}
        for contrast in ("fixed_residual", "learned_tabular_residual", "learned_tabular_residual_minus_fixed_residual"):
            rows = [x for x in paired if x["heldout_plant_decay"] == decay and x["method_minus_nominal"] == contrast]
            paired_summary[str(decay)][contrast] = {
                "mean_cost_difference": _summary([x["mean_cost_difference"] for x in rows]),
                "common_lqr_cost_difference": _summary([x["common_lqr_cost_difference"] for x in rows]),
                "mean_terminal_abs_state_difference": _summary([x["mean_terminal_abs_state_difference"] for x in rows]),
            }

    return {
        "protocol": {
            "training_plant_decay": cfg.plant_decay,
            "heldout_plant_decays": decays,
            "training_initial_state_support": [-1.0, 1.0],
            "heldout_initial_states": initials,
            "heldout_disturbances": ds,
            "horizon": horizon,
            "seeds": seed_list,
            "methods": list(methods),
            "fixed_residual": {"weight": 0.1, "limit": 0.25},
            "matched_conditions": True,
            "common_cost_definition": "sum(x_t^2 + 0.1*u_t^2), using the actually applied nominal-plus-residual action",
            "training_episodes_per_seed": cfg.episodes,
        },
        "summary": summary,
        "paired_summary": paired_summary,
        "per_seed": per_seed,
        "paired_per_seed": paired,
        "limitations": [
            "synthetic scalar plant family only",
            "held-out coefficients and initial states are a small fixed design, not a distributional generalization guarantee",
            "fixed residual and learned tabular residual use different function classes",
            "cost is state-squared plus residual regularization; it is not full actuator energy",
            "no formal stability proof, OOD disturbance test, physical system or robotics validation",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("results/heldout_plant_evaluation.json"))
    args = parser.parse_args()
    result = run_heldout_evaluation()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"protocol": result["protocol"], "summary": result["summary"], "paired_summary": result["paired_summary"]}, indent=2, sort_keys=True))
