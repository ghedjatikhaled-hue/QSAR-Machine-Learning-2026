import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

X = np.array([[1., 4.], [2., 3.], [3., 2.], [4., 1.]])
y = np.array([2., 3., 4., 5.])  # synthetic teaching response
model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
model.fit(X, y)
base = DummyRegressor().fit(X, y)
print(round(float(model.predict([[2., 3.]])[0]), 4))
print(round(float(base.predict([[2., 3.]])[0]), 4))
