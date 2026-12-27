"""Tabular Q-learning residual policy for a perturbed scalar control task.

This is a genuine, deliberately small RL baseline. It is not evidence of
robotic deployment, formal safety, or superiority over model-based control.
The nominal controller remains active; the learned policy selects a bounded
additive residual from a finite action set.
"""
from __future__ import annotations

from dataclasses import dataclass
import math
import random
from typing import Iterable

@dataclass(frozen=True)
class RLConfig:
    episodes: int = 2500
    horizon: int = 60
    bins: int = 81
    state_limit: float = 2.0
    actions: tuple[float, ...] = (-0.20, -0.10, 0.0, 0.10, 0.20)
    alpha: float = 0.12
    gamma: float = 0.97
    epsilon_start: float = 1.0
    epsilon_end: float = 0.04
    epsilon_decay: float = 0.995
    nominal_gain: float = 0.65
    plant_decay: float = 0.9
    disturbance_limit: float = 0.12
    action_penalty: float = 0.02

    def __post_init__(self):
        for name, value, minimum in (("episodes", self.episodes, 1), ("horizon", self.horizon, 1), ("bins", self.bins, 3)):
            if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
                raise ValueError(f"{name} must be an integer >= {minimum}")
        if not isinstance(self.actions, tuple) or not self.actions:
            raise ValueError("actions must be a non-empty tuple")
        vals = (self.state_limit, self.alpha, self.gamma, self.epsilon_start,
                self.epsilon_end, self.epsilon_decay, self.nominal_gain,
                self.plant_decay, self.disturbance_limit, self.action_penalty, *self.actions)
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in vals):
            raise ValueError("all configuration values must be numeric")
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("all configuration values must be finite")
        if self.state_limit <= 0 or not 0 < self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("invalid state limit, learning rate, or discount")
        if not 0.0 <= self.plant_decay <= 1.2:
            raise ValueError("plant_decay must be in [0, 1.2]")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("invalid epsilon range")
        if not 0 < self.epsilon_decay <= 1 or self.disturbance_limit < 0:
            raise ValueError("invalid decay or disturbance limit")
        if any(isinstance(a, bool) or not isinstance(a, (int, float)) for a in self.actions):
            raise ValueError("residual actions must be numeric")
        if len(set(self.actions)) != len(self.actions) or any(abs(a) > 0.25 for a in self.actions):
            raise ValueError("residual actions must be unique and bounded by 0.25")

    def state_index(self, state: float) -> int:
        if not math.isfinite(state):
            raise ValueError("state must be finite")
        clipped = max(-self.state_limit, min(self.state_limit, state))
        return round((clipped + self.state_limit) * (self.bins - 1) / (2 * self.state_limit))


@dataclass
class TabularResidualPolicy:
    config: RLConfig
    q_values: list[list[float]]

    def __post_init__(self):
        if len(self.q_values) != self.config.bins:
            raise ValueError("Q-table row count must match configured bins")
        if any(len(row) != len(self.config.actions) for row in self.q_values):
            raise ValueError("Q-table column count must match configured actions")
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
               for row in self.q_values for value in row):
            raise ValueError("Q-table values must be finite numbers")

    def action(self, state: float) -> float:
        idx = self.config.state_index(state)
        # Stable tie-breaking makes evaluation deterministic.
        best = max(range(len(self.config.actions)), key=lambda i: (self.q_values[idx][i], -i))
        return self.config.actions[best]


def nominal_action(state: float, gain: float = 0.65) -> float:
    if not math.isfinite(state) or not math.isfinite(gain):
        raise ValueError("state and gain must be finite")
    return max(-1.0, min(1.0, -gain * state))


def _step(state: float, residual: float, disturbance: float, cfg: RLConfig) -> float:
    # Synthetic perturbed plant: x[t+1] = plant_decay*x[t] + u_nom + u_res + d.
    nxt = cfg.plant_decay * state + nominal_action(state, cfg.nominal_gain) + residual + disturbance
    return max(-cfg.state_limit, min(cfg.state_limit, nxt))


def train(seed: int = 7, config: RLConfig | None = None) -> TabularResidualPolicy:
    cfg = config or RLConfig()
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")
    rng = random.Random(seed)
    q = [[0.0 for _ in cfg.actions] for _ in range(cfg.bins)]
    epsilon = cfg.epsilon_start
    for _ in range(cfg.episodes):
        state = rng.uniform(-1.0, 1.0)
        # Episode-level disturbance creates a small, partially observable bias.
        disturbance = rng.uniform(-cfg.disturbance_limit, cfg.disturbance_limit)
        for _ in range(cfg.horizon):
            s_idx = cfg.state_index(state)
            if rng.random() < epsilon:
                a_idx = rng.randrange(len(cfg.actions))
            else:
                a_idx = max(range(len(cfg.actions)), key=lambda i: (q[s_idx][i], -i))
            residual = cfg.actions[a_idx]
            nxt = _step(state, residual, disturbance, cfg)
            reward = -(nxt * nxt + cfg.action_penalty * residual * residual)
            n_idx = cfg.state_index(nxt)
            target = reward + cfg.gamma * max(q[n_idx])
            q[s_idx][a_idx] += cfg.alpha * (target - q[s_idx][a_idx])
            state = nxt
        epsilon = max(cfg.epsilon_end, epsilon * cfg.epsilon_decay)
    return TabularResidualPolicy(cfg, q)


def rollout(policy: TabularResidualPolicy | None, initial: float, disturbance: float,
            horizon: int = 60, config: RLConfig | None = None) -> dict:
    cfg = config or (policy.config if policy else RLConfig())
    if policy is not None and (
        policy.config.bins != cfg.bins
        or policy.config.state_limit != cfg.state_limit
        or policy.config.actions != cfg.actions
        or policy.config.nominal_gain != cfg.nominal_gain
        or policy.config.disturbance_limit != cfg.disturbance_limit
        or policy.config.action_penalty != cfg.action_penalty
    ):
        raise ValueError("evaluation config must preserve the policy's state/action/cost interface")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) for v in (initial, disturbance)):
        raise ValueError("initial state and disturbance must be finite numbers")
    if isinstance(horizon, bool) or not isinstance(horizon, int) or horizon <= 0:
        raise ValueError("horizon must be a positive integer")
    if abs(disturbance) > cfg.disturbance_limit:
        raise ValueError("disturbance exceeds configured evaluation envelope")
    state = initial
    states, residuals, costs = [state], [], []
    for _ in range(horizon):
        residual = policy.action(state) if policy else 0.0
        if abs(residual) > 0.25:
            raise ValueError("policy residual exceeds hard action bound")
        state = _step(state, residual, disturbance, cfg)
        residuals.append(residual)
        costs.append(state * state + cfg.action_penalty * residual * residual)
        states.append(state)
    return {"states": states, "residuals": residuals, "costs": costs,
            "mean_cost": sum(costs) / len(costs), "terminal_abs_state": abs(states[-1])}


def evaluate(policy: TabularResidualPolicy, disturbances: Iterable[float] = (-0.12, -0.06, 0.0, 0.06, 0.12),
             initial: float = 0.8, horizon: int = 60) -> dict:
    ds = list(disturbances)
    if not ds:
        raise ValueError("at least one evaluation disturbance is required")
    baseline_runs = [rollout(None, initial, d, horizon, policy.config) for d in ds]
    learned_runs = [rollout(policy, initial, d, horizon, policy.config) for d in ds]
    base = sum(r["mean_cost"] for r in baseline_runs) / len(ds)
    learned = sum(r["mean_cost"] for r in learned_runs) / len(ds)
    return {
        "episodes": policy.config.episodes,
        "evaluation_disturbances": ds,
        "baseline_mean_cost": base,
        "learned_mean_cost": learned,
        "relative_cost_change": (learned - base) / base if base else 0.0,
        "baseline_mean_terminal_abs_state": sum(r["terminal_abs_state"] for r in baseline_runs) / len(ds),
        "learned_mean_terminal_abs_state": sum(r["terminal_abs_state"] for r in learned_runs) / len(ds),
        "interpretation": "Synthetic held-out disturbance sweep; no real-world or safety guarantee."
    }



_T_CRIT_975 = {
    1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571,
    6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
    11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131,
    16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086,
    21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064, 25: 2.060,
    26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042,
}


def evaluate_seeds(
    seeds: list[int],
    *,
    config: RLConfig | None = None,
    disturbances: Iterable[float] = (-0.12, -0.06, 0.0, 0.06, 0.12),
    initial: float = 0.8,
    horizon: int = 60,
) -> dict:
    """Run paired fixed-grid in-envelope evaluations across independent training seeds.

    The confidence interval is a two-sided 95% Student-t interval over
    seed-level paired mean-cost differences. The disturbance grid is fixed
    across policies and seeds; this is not a random-effects or real-world
    uncertainty model.
    """
    if not isinstance(seeds, list) or len(seeds) < 2:
        raise ValueError("at least two training seeds are required")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in seeds):
        raise ValueError("training seeds must be integers")
    if len(set(seeds)) != len(seeds):
        raise ValueError("training seeds must be unique")
    ds = list(disturbances)
    if not ds:
        raise ValueError("at least one held-out disturbance is required")
    cfg = config or RLConfig()
    per_seed = []
    deltas = []
    relative_changes = []
    wins = 0
    for seed in seeds:
        policy = train(seed=seed, config=cfg)
        result = evaluate(policy, disturbances=ds, initial=initial, horizon=horizon)
        delta = result["learned_mean_cost"] - result["baseline_mean_cost"]
        deltas.append(delta)
        relative_changes.append(result["relative_cost_change"])
        wins += delta < 0
        per_seed.append({
            "seed": seed,
            "baseline_mean_cost": result["baseline_mean_cost"],
            "learned_mean_cost": result["learned_mean_cost"],
            "paired_cost_delta": delta,
            "relative_cost_change": result["relative_cost_change"],
            "baseline_mean_terminal_abs_state": result["baseline_mean_terminal_abs_state"],
            "learned_mean_terminal_abs_state": result["learned_mean_terminal_abs_state"],
        })
    count = len(deltas)
    mean_delta = sum(deltas) / count
    variance = sum((value - mean_delta) ** 2 for value in deltas) / (count - 1)
    sample_std = math.sqrt(variance)
    degrees_of_freedom = count - 1
    if degrees_of_freedom in _T_CRIT_975:
        critical = _T_CRIT_975[degrees_of_freedom]
    else:
        z = 1.959963984540054
        df = float(degrees_of_freedom)
        critical = (
            z
            + (z**3 + z) / (4.0 * df)
            + (5.0 * z**5 + 16.0 * z**3 + 3.0 * z) / (96.0 * df**2)
            + (3.0 * z**7 + 19.0 * z**5 + 17.0 * z**3 - 15.0 * z) / (384.0 * df**3)
        )
    half_width = critical * sample_std / math.sqrt(count)
    return {
        "seed_count": count,
        "seeds": list(seeds),
        "evaluation_disturbances": ds,
        "paired_mean_cost_delta": mean_delta,
        "paired_cost_delta_sample_std": sample_std,
        "paired_cost_delta_95pct_t_interval": [mean_delta - half_width, mean_delta + half_width],
        "degrees_of_freedom": degrees_of_freedom,
        "t_critical_975": critical,
        "mean_relative_cost_change": sum(relative_changes) / count,
        "learned_policy_win_rate_across_seeds": wins / count,
        "per_seed": per_seed,
        "interpretation": "Synthetic fixed-grid paired evaluation; interval quantifies seed variation only.",
    }
