import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X = np.arange(10, dtype=float).reshape(-1, 1)
y = np.array([0, 0, 0, 0, 0, 0, 0, 1, 0, 1])
for weight in [None, "balanced"]:
    model = make_pipeline(StandardScaler(),
        LogisticRegression(class_weight=weight))
    model.fit(X, y)  # synthetic data only
    score = model.predict_proba([[6.]])[0, 1]
    print(weight, round(float(score), 4))
