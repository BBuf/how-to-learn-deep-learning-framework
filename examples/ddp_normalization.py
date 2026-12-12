"""Compare local and global per-sample means with two real CPU Gloo ranks."""
from contextlib import nullcontext
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch.nn.parallel import DistributedDataParallel as DDP


def masked_window(model, optimizer, microbatches):
    """Accumulate one global per-token mean across ranks and microbatches."""
    optimizer.zero_grad(set_to_none=True)
    count = sum(mask.sum() for _, mask in microbatches)
    dist.all_reduce(count)
    if count.item() == 0:
        # All ranks take the same branch. Even an SGD momentum step can
        # move the weight if an empty window is treated as zero gradient.
        return None
    scale = dist.get_world_size() / count.item()
    for step, (x, mask) in enumerate(microbatches):
        sync = step == len(microbatches) - 1
        with nullcontext() if sync else model.no_sync():
            # An empty masked sum remains connected to the DDP graph.
            loss = model(x).square()[mask].sum() * scale
            loss.backward()
    grad = model.module.weight.grad.item()
    optimizer.step()
    return grad


def check_accumulation(model, rank):
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
    # 99 denotes padding. Rank 0 has an empty final microbatch.
    values = torch.tensor([[[1., 99., 99.], [99., 99., 99.]],
                           [[99., 99., 99.], [2., 3., 4.]]])[rank]
    inputs = values.unsqueeze(-1)
    valid = inputs != 99
    window = list(zip(inputs, valid))
    grad = masked_window(model, optimizer, window)
    # Independent single-process check over the concatenated valid samples.
    weight = torch.tensor(1., requires_grad=True)
    (weight * torch.arange(1., 5.)).square().mean().backward()
    torch.testing.assert_close(grad, weight.grad.item())
    before = model.module.weight.detach().clone()
    torch.testing.assert_close(before, torch.tensor([[0.85]]))
    empty = [(x, torch.zeros_like(mask)) for x, mask in window]
    assert masked_window(model, optimizer, empty) is None
    torch.testing.assert_close(model.module.weight, before, rtol=0, atol=0)
    if rank == 0:
        print(f"masked window | gradient = {grad:.6f} | weight = {before.item():.6f}")
        print(f"empty window  | step skipped | weight = {model.module.weight.item():.6f}")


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
        check_accumulation(model, rank)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        rendezvous = (Path(folder) / "rendezvous").as_uri()
        mp.spawn(worker, args=(rendezvous,), nprocs=2, join=True)
