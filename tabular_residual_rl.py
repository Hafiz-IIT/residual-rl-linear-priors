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
    disturbance_limit: float = 0.12
    action_penalty: float = 0.02

    def __post_init__(self):
        if self.episodes <= 0 or self.horizon <= 0 or self.bins < 3:
            raise ValueError("episodes/horizon must be positive and bins >= 3")
        vals = (self.state_limit, self.alpha, self.gamma, self.epsilon_start,
                self.epsilon_end, self.epsilon_decay, self.nominal_gain,
                self.disturbance_limit, self.action_penalty, *self.actions)
        if not all(math.isfinite(v) for v in vals):
            raise ValueError("all configuration values must be finite")
        if self.state_limit <= 0 or not 0 < self.alpha <= 1 or not 0 <= self.gamma <= 1:
            raise ValueError("invalid state limit, learning rate, or discount")
        if not 0 <= self.epsilon_end <= self.epsilon_start <= 1:
            raise ValueError("invalid epsilon range")
        if not 0 < self.epsilon_decay <= 1 or self.disturbance_limit < 0:
            raise ValueError("invalid decay or disturbance limit")
        if not self.actions or any(abs(a) > 0.25 for a in self.actions):
            raise ValueError("residual action set must be non-empty and bounded by 0.25")

    def state_index(self, state: float) -> int:
        if not math.isfinite(state):
            raise ValueError("state must be finite")
        clipped = max(-self.state_limit, min(self.state_limit, state))
        return round((clipped + self.state_limit) * (self.bins - 1) / (2 * self.state_limit))


@dataclass
class TabularResidualPolicy:
    config: RLConfig
    q_values: list[list[float]]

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
    # Synthetic perturbed plant: x[t+1] = 0.9*x[t] + u_nom + u_res + d.
    nxt = 0.9 * state + nominal_action(state, cfg.nominal_gain) + residual + disturbance
    return max(-cfg.state_limit, min(cfg.state_limit, nxt))


def train(seed: int = 7, config: RLConfig | None = None) -> TabularResidualPolicy:
    cfg = config or RLConfig()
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
    if not math.isfinite(initial) or not math.isfinite(disturbance) or horizon <= 0:
        raise ValueError("finite initial/disturbance and positive horizon required")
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
