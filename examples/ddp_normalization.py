"""Compare local and global per-sample means with two real CPU Gloo ranks."""
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


def worker(rank, rendezvous):
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(seconds=60))
    try:
        model = DDP(torch.nn.Linear(1, 1, bias=False))
        with torch.no_grad():
            model.module.weight.fill_(1)
        for name, batches in [("unequal", ([1.], [2., 3., 4.])),
                              ("equal", ([1., 2.], [3., 4.]))]:
            x = torch.tensor(batches[rank]).view(-1, 1)
            count = torch.tensor(len(x))
            dist.all_reduce(count)
            # At w=1 the gradient of (w*x)^2 is 2*x^2.
            sums = [sum(2 * v * v for v in batch) for batch in batches]
            local_mean = sum(s / len(b) for s, b in zip(sums, batches)) / len(batches)
            global_mean = sum(sums) / sum(map(len, batches))
            for reduction, reference in [("local mean", local_mean), ("global mean", global_mean)]:
                model.zero_grad(set_to_none=True)
                losses = model(x).square()
                if reduction == "global mean":
                    loss = losses.sum() * (dist.get_world_size() / count.item())
                else:
                    loss = losses.mean()
                loss.backward()
                grad = model.module.weight.grad.item()
                torch.testing.assert_close(grad, reference, rtol=1e-6, atol=1e-6)
                if rank == 0:
                    print(f"{name:7} | {reduction:11} | gradient = {grad:.6f}", flush=True)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        rendezvous = (Path(folder) / "rendezvous").as_uri()
        mp.spawn(worker, args=(rendezvous,), nprocs=2, join=True)
