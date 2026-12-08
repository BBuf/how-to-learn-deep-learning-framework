# Reconstruct the tensor represented by local shards

OneFlow records a global tensor's placement and its split, broadcast or partial-sum distribution (SBP). For a one-dimensional placement, **split** gives each rank a slice along the chosen axis, **broadcast** represents the same logical values on each rank, and **partial sum** represents a logical value by a sum of contributions. A local array's shape alone cannot distinguish broadcast and partial sum. [Global tensor reading list](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L61-L69) · [OneFlow SBP documentation](https://docs.oneflow.org/en/master/parallelism/02_sbp.html)

For `C = A @ B`, splitting the output-row dimension of `A` with replicated `B` gives final output rows on each rank. Splitting the contraction dimension of both operands gives each rank a contribution to *every* output element. The following two-rank reconstruction runs on one CPU with NumPy.

```python
import numpy as np

a = np.array([[1, 3, 2], [-1, 1, -2], [2, -1, 0]])
b = np.array([[2, -1], [-1, 2], [1, -3]])
reference = a @ b

rows = np.array_split(a, 2, axis=0)
row_outputs = [part @ b for part in rows]
assert [v.shape for v in row_outputs] == [(2, 2), (1, 2)]
np.testing.assert_array_equal(np.concatenate(row_outputs), reference)

a_parts = np.array_split(a, 2, axis=1)
b_parts = np.array_split(b, 2, axis=0)
partial = [left @ right for left, right in zip(a_parts, b_parts)]
assert all(value.shape == reference.shape for value in partial)
np.testing.assert_array_equal(sum(partial), reference)

relu = lambda x: np.maximum(x, 0)
np.testing.assert_array_equal(relu(sum(partial)), relu(reference))
assert np.any(sum(map(relu, partial)) != relu(reference))
```

For the first layout, each rank can apply ReLU to its own rows and concatenate the results. In the second layout a negative contribution on one rank can cancel a positive one on the other. Preserve the order of reduction and activation when changing a graph's distribution. In a physical deployment OneFlow can insert boxing to reconcile producer and consumer SBP requirements. The numerical example specifies the required values and leaves communication algorithm and topology to the runtime.
