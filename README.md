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

## Executed ten-seed result
A paired evaluation on the fixed five-point in-envelope disturbance grid favored the learned residual in 10/10 seeds. Mean paired cost difference (residual − nominal) was −0.00868466, with a 95% Student-t interval [−0.00946875, −0.00790057]. The archived output is attached to [CI run 51772292367](https://github.com/Hafiz-IIT/residual-rl-linear-priors/actions/runs/51772292367).

## Evidence and terminology boundary
The repository contains a genuine tabular Q-learning residual baseline. The result is limited to one synthetic scalar plant, one training configuration, one initial state, one horizon and an in-envelope disturbance grid. It does not establish OOD generalization, stability, physical/robotics validity, deep RL or general policy superiority. Independent reproduction and broader plant/disturbance evaluation remain outstanding.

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
