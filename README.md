# Bounded Residual Control with a Linear Baseline

A scalar control research scaffold studying bounded residual corrections alongside an inspectable nominal controller.

## Research question
Can a bounded learned residual policy complement a nominal controller under bounded plant disturbances, and under what conditions does it improve or degrade matched-baseline performance?

## Implemented
- Configurable nominal linear controller and deterministic fixed-residual diagnostic.
- A tabular Q-learning residual policy with a finite, explicitly bounded residual action set.
- Episode-level bounded disturbance training in a synthetic scalar plant.
- Seeded training and deterministic evaluation.
- Matched nominal-only versus learned-residual rollouts on a held-out disturbance sweep.
- Unit tests for reproducibility, action bounds, finite metrics, and invalid inputs.

## Run
    python demo.py
    python evaluate_tabular_residual_rl.py
    python -m unittest discover -s tests -v

## Evidence and terminology boundary
The repository now contains a genuine tabular RL baseline. It is **not** deep RL, a robotic controller, a formal safety certificate, or evidence of superiority. The plant is synthetic and scalar; the evaluation sweep is deliberately small. Reported outcomes must be interpreted as diagnostic results until expanded multi-seed experiments, stronger control baselines, uncertainty analysis, and external replication are completed.

## Research roadmap
1. Expand multi-seed training and held-out disturbance distributions.
2. Add stronger nominal-control and model-based baselines.
3. Measure constraint violations, transient response, robustness and seed variance.
4. Extend to higher-dimensional systems only after the scalar protocol is stable and reproducible.
5. Restore robotics/deep-RL claims only with actual environment integration and corresponding evidence.

## Related work
- [Safe RL Action Gate](https://github.com/Hafiz-IIT/safe-rl-action-gate)
- [Koopman Control Lab](https://github.com/Hafiz-IIT/koopman-control-lab)
- [Hybrid LQR + RL Control](https://github.com/Hafiz-IIT/hybrid-lqr-rl-control)
- [Manuscript in preparation](https://github.com/Hafiz-IIT/residual-rl-linear-priors-paper)
