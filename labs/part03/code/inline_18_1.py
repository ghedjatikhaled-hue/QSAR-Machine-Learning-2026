import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.inspection import permutation_importance

rng = np.random.default_rng(42)
X = rng.normal(size=(60, 2))
y = 3 * X[:, 0] + 0.1 * rng.normal(size=60)  # synthetic
model = LinearRegression().fit(X[:40], y[:40])
result = permutation_importance(model, X[40:], y[40:],
    scoring="neg_mean_absolute_error", n_repeats=5, random_state=42)
print(result.importances_mean.round(4).tolist())
