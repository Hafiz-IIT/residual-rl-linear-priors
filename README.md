# Residual RL with Linear Priors

A reproducible synthetic scalar-control laboratory comparing a nominal linear controller, a fixed bounded residual, and a tabular Q-learning residual.

## Implemented
- nominal scalar feedback controller
- fixed bounded cubic residual baseline
- tabular Q-learning residual policy
- deterministic training and paired multi-seed evaluation
- configurable plant-decay coefficient
- held-out plant-coefficient and initial-state evaluation
- mean cost, terminal state, peak state and paired seed-level differences
- tests and CI artifacts

## Completed experiments

**Primary in-envelope experiment:** the learned residual had lower cost in 10/10 seeds; mean paired cost difference was −0.00868466, with a 95% Student-t interval [−0.00946875, −0.00790057]. [CI run 51772292367](https://github.com/Hafiz-IIT/residual-rl-linear-priors/actions/runs/51772292367).

**Held-out plant/initial-state evaluation:** policies trained at plant decay 0.9 were evaluated without retraining at held-out coefficients 0.82, 0.94 and 0.98, and initial states outside the training interval. Mean costs for nominal/fixed/learned were 0.01123/0.01013/0.00690, 0.01671/0.01432/0.00734, and 0.01927/0.01633/0.00813. Learned-minus-nominal paired cost differences were −0.00433, −0.00937 and −0.01114, with 95% Student-t intervals below zero. [CI run 52157084666](https://github.com/Hafiz-IIT/residual-rl-linear-priors/actions/runs/52157084666).

## Evidence boundary

Both experiments use a synthetic scalar plant family. The held-out evaluation changes plant decay and initial-state support but keeps disturbances in the training envelope. It does not establish generalization to arbitrary plants or unseen disturbance magnitudes, stability, physical-system validity, robotics performance or a safety guarantee. The tabular Q-learning implementation is not deep RL.


## Shared external cost metric

The held-out evaluation also reports J_common = sum(x_t^2 + 0.1*u_t^2). Mean costs for nominal/fixed/learned were 2.4631/2.4274/2.2555, 2.8020/2.6859/2.2905, and 2.9602/2.8106/2.3389 at plant decays 0.82/0.94/0.98. The same formula is used in the companion LQR study, but the plant/condition grids and total-action limits differ; these are not direct head-to-head results. [CI run 52159671831](https://github.com/Hafiz-IIT/residual-rl-linear-priors/actions/runs/52159671831).
