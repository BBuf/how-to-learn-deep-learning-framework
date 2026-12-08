# Which tensor owns these values?

The archived [view and contiguous readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L13-L16) explain layouts. When reviewing an unexpected allocation, inspect the layout before and after the exact transformation. A CPU tensor element at indices `i,j` addresses storage element `storage_offset + i * stride(0) + j * stride(1)`. Strides and offsets count elements. A raw pointer from a slice may start later in the same allocation.

```python
import torch

base = torch.arange(12).reshape(3, 4)
part = base[1:, 1:3]
assert (part.storage_offset(), part.stride()) == (5, (4, 1))
part[0, 0] = 99
assert base[1, 1].item() == 99

t = base.T
assert t.stride() == (1, 4)
try:
    t.view(-1)
except RuntimeError:
    pass
else:
    raise AssertionError("the transposed axes cannot collapse to one stride")
flat = t.reshape(-1)
assert flat.tolist() == [0, 4, 8, 1, 99, 9, 2, 6, 10, 3, 7, 11]
flat[0] = -5
assert base[0, 0].item() == 0

selected = base[[0, 2]]
selected.zero_()
assert base[2, 3].item() == 11
base[[0, 2]] = 0
assert base[2, 3].item() == 0
```

The transpose changes metadata; advancing through its flattened logical order would require changing strides at each column boundary. `reshape` can materialize that order. Advanced indexing creates another allocation when used to **read**; indexed assignment invokes a write into the indexed tensor. To diagnose an actual operator, compare values and writes on fresh small inputs before timing any larger copy. [PyTorch tensor views](https://docs.pytorch.org/docs/2.15/tensor_view.html) · [Tensor.view stride condition](https://docs.pytorch.org/docs/2.15/generated/torch.Tensor.view.html)
