"""Run a paired synthetic evaluation over ten independent training seeds."""
import json

from tabular_residual_rl import RLConfig, evaluate_seeds

if __name__ == "__main__":
    config = RLConfig()
    result = evaluate_seeds(
        list(range(10)),
        config=config,
        disturbances=(-0.12, -0.06, 0.0, 0.06, 0.12),
        initial=0.8,
        horizon=60,
    )
    print(json.dumps(result, indent=2, sort_keys=True))
