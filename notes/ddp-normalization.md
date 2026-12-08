# Account for unequal sample counts in a DDP step

Default DistributedDataParallel (DDP) averages parameter gradients across participating ranks. If each rank differentiates its local mean, a rank with one valid sample gets the same weight as a rank with three. To reproduce a global per-sample mean, sum losses locally and multiply by `world_size / global_sample_count`. The same reasoning applies when averaging over non-padding tokens. [DDP documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html) · [Distributed collectives](https://docs.pytorch.org/docs/2.15/distributed.html)

Save the following as a Python file and run it with a build that includes Gloo. Both processes join both backward passes. This assumes the default DDP reduction, without a custom communication hook.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP

def worker(rank, rendezvous):
    from datetime import timedelta
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    try:
        model = DDP(torch.nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            model.module.weight.fill_(1)
        x = torch.tensor([1.] if rank == 0 else [2., 3., 4.]).reshape(-1, 1)
        n = torch.tensor(len(x))
        dist.all_reduce(n, op=dist.ReduceOp.SUM)
        for weight_counts in (False, True):
            model.zero_grad(set_to_none=True)
            losses = model(x).square()
            loss = (losses.sum() * (dist.get_world_size() / n.item())
                    if weight_counts else losses.mean())
            loss.backward()
            # d(w*x)^2/dw at w=1 is 2*x^2.
            expected = 2 * (1+4+9+16) / 4 if weight_counts else (2 + 2*(4+9+16)/3)/2
            torch.testing.assert_close(model.module.weight.grad,
                                       torch.tensor([[expected]]))
    finally:
        dist.destroy_process_group()

if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        path = (Path(folder) / "rendezvous").as_uri()
        mp.spawn(worker, args=(path,), nprocs=2, join=True)
```

The corrected gradient is 15. The local-mean control yields about 10.67. The example assumes a positive global sample count and equal numbers of synchronized steps; handling ranks that stop iterating requires a separate collective participation strategy. A token objective should count exactly the elements included in the loss numerator, including any ignore mask.
