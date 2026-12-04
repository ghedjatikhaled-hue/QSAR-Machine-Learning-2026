import numpy as np

a = np.array([1, 1, 0, 1], dtype=np.int64)
b = np.array([1, 0, 1, 1], dtype=np.int64)
c = int(a @ b)
u = int(a.sum() + b.sum() - c)
print(c / u if u else None)
