"""Run a deterministic synthetic evaluation; output is diagnostic, not a claim."""
import json
from tabular_residual_rl import RLConfig, evaluate, train

if __name__ == "__main__":
    config = RLConfig()
    policy = train(seed=2026, config=config)
    print(json.dumps(evaluate(policy), indent=2, sort_keys=True))
