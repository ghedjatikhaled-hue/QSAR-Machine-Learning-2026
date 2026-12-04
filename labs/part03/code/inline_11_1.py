import numpy as np
from sklearn.model_selection import GroupShuffleSplit

groups = np.array(["A", "A", "B", "B", "C", "D"])
X = np.arange(len(groups)).reshape(-1, 1)
train, test = next(GroupShuffleSplit(n_splits=1,
    test_size=0.25, random_state=42).split(X, groups=groups))
assert not set(groups[train]) & set(groups[test])
print("group separation verified")
