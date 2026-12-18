import sys
import numpy as np
import pandas as pd

sys.path.insert(0, "src")

from quantlab.strategy import Strategy
from quantlab.walk_forward import WalkForwardValidator

np.random.seed(42)

prices = 100 * np.exp(np.cumsum(np.random.normal(0.0005, 0.015, 500)))

data = pd.DataFrame({"Close": prices})

validator = WalkForwardValidator(train_size=0.7)

result = validator.validate(
    data,
    Strategy.simple_moving_average_crossover,
    params={"short_window": 10, "long_window": 30},
)

print("\nTRAINING PERFORMANCE")
print(result["training_metrics"])

print("\nTESTING PERFORMANCE")
print(result["testing_metrics"])

print("\nWALK-FORWARD VALIDATION SUCCESSFUL!")
