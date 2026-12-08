# Detect duplicate samples in an iterable input pipeline

Each DataLoader worker receives its own copy of an `IterableDataset`. If its iterator starts at record zero everywhere, two workers can produce two complete passes over the input. In distributed training the same issue also exists across ranks. Give each rank-worker pair one partition before expensive decoding or augmentation.

```python
import torch
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

class RecordIds(IterableDataset):
    def __init__(self, count, rank, world):
        self.count, self.rank, self.world = count, rank, world

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        shard = self.rank * workers + worker
        yield from range(shard, self.count, self.world * workers)

def records(count, rank, world, workers):
    options = {"multiprocessing_context": "spawn"} if workers else {}
    loader = DataLoader(RecordIds(count, rank, world), batch_size=None,
                        num_workers=workers, **options)
    return list(loader)

if __name__ == "__main__":
    reference = records(17, 0, 1, 0)
    left, right = [records(17, rank, 2, 2) for rank in (0, 1)]
    assert not set(left).intersection(right)
    assert sorted(left + right) == reference == list(range(17))
```

Save the block as a Python file so spawned children can import the dataset class. The rank is injected in the parent, so worker processes never initialize a distributed process group. This partition formula assumes every rank has the same worker count. For compressed shards or a remote stream, assign disjoint files or broker partitions first. Shuffling a duplicated stream only changes the order of the duplicates.

[Original DataLoader article](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L17-L21) · [PyTorch multiprocessing data loading](https://docs.pytorch.org/docs/2.15/data.html#multi-process-data-loading) · [IterableDataset implementation](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/torch/utils/data/dataset.py)
