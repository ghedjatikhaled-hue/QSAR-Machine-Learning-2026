import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

y = np.array([5., 6., 7.])
p = np.array([5.2, 5.6, 6.8])
print(round(mean_absolute_error(y, p), 4))
print(round(float(np.sqrt(np.mean((y-p)**2))), 4))
print(round(r2_score(y, p, force_finite=False), 4))
