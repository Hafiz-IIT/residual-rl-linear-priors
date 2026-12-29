# Roadmap

## Completed
- [x] Nominal scalar feedback and fixed bounded residual baselines
- [x] Tabular Q-learning residual with bounded action set
- [x] Deterministic training and ten-seed evaluation
- [x] Held-out plant-decay and initial-state evaluation without retraining
- [x] Paired seed-level cost differences and Student-t intervals
- [x] Shared external cost metric with explicit non-comparability caveat
- [x] Regression tests and CI artifacts

## Remaining research work
1. Evaluate stochastic and out-of-envelope disturbances, including disturbance-magnitude shifts.
2. Add matched action/state constraints and report divergence and saturation for every seed.
3. Compare against tuned LQR/MPC and fixed-residual baselines under identical plant grids and action limits.
4. Test training-seed and environment-seed variation separately.
5. Add ablations for state discretization, residual action set, exploration schedule and training budget.
6. Independently reproduce the held-out results and verify manuscript tables against raw outputs.

Current evidence is tabular Q-learning on a synthetic scalar plant family, not deep RL or physical-system validation. The existing favorable results apply only to the declared held-out coefficients and initial-state ranges.
