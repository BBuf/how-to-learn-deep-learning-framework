# Check an incremental KV cache across request and page boundaries

The [PanGu inference reading](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L115-L117) explains why autoregressive decoding can reuse old keys and values. As of December 8, 2026, MindSpore's October 30 core release is **2.11**, while the MindSpore Transformers package has its own **2.1.0** release. Its documentation identifies PyNative as the primary development path since 2.0. When following an earlier graph-mode example, record the package, model implementation and execution mode. [Core release](https://www.mindspore.cn/version-updates/zh/2_11) · [Transformers 2.1.0](https://pypi.org/project/mindformers/2.1.0/) · [Transformers documentation](https://www.mindspore.cn/mindformers/docs/en/r2.1.0/index.html)

The documented Llama implementation accepts a valid length per sequence, a block table that maps its logical pages to physical pages, and a slot mapping for token writes. Compare the current-token attention output against full-prefix attention before adding batching optimizations. This NumPy oracle uses a one-head decoder and page size two. Requests A and B advance independently and occupy interleaved physical pages. [Llama cache inputs](https://www.mindspore.cn/mindformers/docs/zh-CN/r2.1.0/_modules/mindformers/models/llama/llama.html)

```python
import numpy as np

def attend(q, keys, values):
    logits = np.asarray(keys) @ q / np.sqrt(len(q))
    p = np.exp(logits - np.max(logits))
    return (p / p.sum()) @ np.asarray(values)

rng = np.random.default_rng(41)
page_size = 2
pages = {"A": [2, 0], "B": [1, 3]}
history = {key: [] for key in pages}
K, V = np.full((8, 3), np.nan), np.full((8, 3), np.nan)

def slots(page_table, length):
    return [page_table[t // page_size] * page_size + t % page_size for t in range(length)]

for key in ["A", "B", "A", "A", "B", "B", "A"]:
    q, k, v = rng.normal(size=(3, 3))
    past = history[key]
    past.append((k, v))
    valid = slots(pages[key], len(past))
    K[valid[-1]], V[valid[-1]] = k, v
    expected = attend(q, *zip(*past))
    np.testing.assert_allclose(attend(q, K[valid], V[valid]), expected)

# Release A and reuse its pages. Old values remain physically present.
q, k, v = rng.normal(size=(3, 3))
first = slots(pages["A"], 1)
K[first[0]], V[first[0]] = k, v
np.testing.assert_allclose(attend(q, K[first], V[first]), v)
stale = slots(pages["A"], 4)
assert not np.allclose(attend(q, K[stale], V[stale]), v)
```

This example makes three errors observable: using a batch-global position, treating logical pages as contiguous physical memory, and reading stale slots after reuse. When extending the check to a model, preserve per-request position IDs, masks and head layout, then compare pre-sampling logits at prefill and each decode step. The oracle checks cache semantics on CPU; backend kernels and throughput require a deployment run.
