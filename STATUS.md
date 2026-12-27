# Status

Two synthetic scalar-control experiments are completed in CI.

1. **Primary in-envelope experiment:** ten-seed paired evaluation on a fixed five-point disturbance grid. Mean paired cost difference (learned residual − nominal) was −0.00868466, 95% Student-t interval [−0.00946875, −0.00790057]; 10/10 seeds favored the learned residual.
2. **Held-out plant/initial-state evaluation:** policies trained at plant decay 0.9 and initial-state support [-1,1] were evaluated without retraining at held-out decays 0.82, 0.94 and 0.98, with initial states outside the training interval. The learned residual had lower mean cost than both nominal-only and fixed residual on all three coefficients. Learned-minus-nominal paired cost differences were −0.00433, −0.00937 and −0.01114; all three 95% Student-t intervals were below zero. See [CI run 52157084666](https://github.com/Hafiz-IIT/residual-rl-linear-priors/actions/runs/52157084666).

This is a bounded transfer result for a small synthetic scalar family. Disturbances remain in the training envelope. It is not a general OOD-disturbance result, stability proof, deep-RL result, physical validation or robotics deployment. Independent reproduction and broader plant/disturbance evaluation remain outstanding.
