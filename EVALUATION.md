# Evaluation protocol

## Objective
Compare nominal-only control with nominal control plus a learned bounded residual under matched scalar-plant conditions.

## Policies
1. Nominal-only: residual disabled.
2. Fixed residual: existing deterministic nonlinear correction (diagnostic ablation).
3. Learned residual: tabular Q-learning policy selecting from a finite bounded residual action set.

## Training and evaluation separation
- Training uses seeded episode-level disturbances bounded by the configured envelope.
- The evaluation script uses a fixed disturbance sweep and a separately initialized policy.
- The same initial state, horizon and disturbance are used for nominal-only and learned-residual comparisons.
- The current sweep is a small diagnostic set, not a statistically powered benchmark.

## Metrics
Mean stage cost, terminal absolute state, relative cost change, residual action magnitude, and constraint-bound compliance. Future evaluations should add peak state, settling time, action saturation, divergence/non-finite rates, and uncertainty intervals across independent training seeds.

## Reproduction
    python evaluate_tabular_residual_rl.py
    python -m unittest discover -s tests -v

## Current evidence boundary
CI tests establish deterministic behavior and configured invariants on the tested commit. They do not establish that the learned policy outperforms the baseline, generalizes beyond the chosen synthetic disturbance sweep, transfers to physical systems, or provides a formal safety/stability guarantee. No robotics or real-world deployment is claimed.


## Multi-seed analysis

`evaluate_seeds` and `evaluate_multiseed_residual_rl.py` run the learned tabular policy across ten fixed training seeds and evaluate each against the nominal-only baseline on the same fixed disturbance grid. The primary comparison is the per-seed paired mean-cost difference. The runner reports sample standard deviation, a two-sided 95% Student-t interval across seeds, relative cost change, and the fraction of seeds where the learned policy has lower cost. The interval describes training-seed variation only; it does not quantify environment, model, or deployment uncertainty. No superiority claim is made until the runner is executed and its complete output is inspected.
