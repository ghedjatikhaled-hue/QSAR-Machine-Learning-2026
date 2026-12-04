import numpy as np
rng = np.random.default_rng(42)
y = np.array([0, 0, 1, 0, 1, 0])  # synthetic
perm = rng.permutation(len(y))
assert np.array_equal(np.sort(y), np.sort(y[perm]))
G = np.array(["A", "A", "B", "C", "C", "C"])
groups = np.unique(G)
drawn = rng.choice(groups, size=len(groups), replace=True)
rows = np.concatenate([np.flatnonzero(G == g) for g in drawn])
print(perm.tolist(), drawn.tolist(), rows.tolist())
