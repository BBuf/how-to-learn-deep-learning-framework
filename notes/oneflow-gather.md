# Gather from a table distributed by row

The OneFlow `gather` user operator replaces the selected input dimension with the entire index shape. For a table `[5, 3]`, indices `[2, 2]` and axis zero, the logical result has shape `[2, 2, 3]`. This detail matters when following the [original gather primitive article](https://zobinhuang.github.io/sec_learning/Tech_System_And_Network/Oneflow_Gather_Primitive_Development/index.html) through the current pinned operator.

With a replicated input, splitting index dimension `i` splits output dimension `axis + i`. With a table split along the gather axis and replicated indices, the declared output is partial sum. Each rank receives all requested IDs and contributes rows it owns. The kernel caches the local slice boundaries and subtracts the lower bound from each logical ID. On CPU, entries outside that local interval contribute zeros. [Shape and SBP](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/user/ops/gather_op.cpp#L21-L83) · [Kernel and offset](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/user/kernels/gather_kernel.cpp#L67-L107) · [CPU lookup](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/user/kernels/gather_kernel_util.cpp)

```python
import numpy as np

table = np.arange(15).reshape(5, 3) + 1
ids = np.array([[4, 0], [2, 4]])
def local_contribution(local_rows, first_id, ids):
    local_ids = ids - first_id
    owned = (local_ids >= 0) & (local_ids < len(local_rows))
    out = np.zeros((*ids.shape, local_rows.shape[1]), dtype=local_rows.dtype)
    out[owned] = local_rows[local_ids[owned]]
    return out

left = local_contribution(table[:3], 0, ids)
right = local_contribution(table[3:], 3, ids)
assert left.shape == right.shape == (2, 2, 3)
np.testing.assert_array_equal(left + right, table[ids])
np.testing.assert_array_equal(right[0, 0], right[1, 1])
assert np.count_nonzero(left[0, 0]) == np.count_nonzero(right[1, 0]) == 0
```

Use known in-range, nonnegative logical IDs for this diagnostic. Zero contribution is expected when another shard owns the ID; it does not validate an out-of-range ID at the application boundary. A failure only at the partition boundary is a reason to inspect the global lower offset; a failure for multidimensional indices is a reason to inspect the inferred output axes.
