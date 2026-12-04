import numpy as np
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

X = np.arange(24, dtype=float).reshape(12, 2)
y = np.arange(12, dtype=float) + 1  # synthetic
G = np.repeat(np.arange(6), 2)
pipe = Pipeline([("scale", StandardScaler()), ("model", Ridge())])
search = GridSearchCV(pipe, {"model__alpha": [0.1, 1., 10.]},
    scoring="neg_mean_absolute_error", cv=GroupKFold(3))
search.fit(X, y, groups=G)
print(search.best_params_)
print(round(float(-search.best_score_), 5))
