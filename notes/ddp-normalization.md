# Account for unequal sample counts in a DDP step

Default DistributedDataParallel (DDP) averages parameter gradients across participating ranks. If each rank differentiates its local mean, a rank with one valid sample gets the same weight as a rank with three. To reproduce a global per-sample mean, sum losses locally and multiply by `world_size / global_sample_count`. The same reasoning applies when averaging over non-padding tokens. [DDP documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html) · [Distributed collectives](https://docs.pytorch.org/docs/2.15/distributed.html)

Run the [two-rank CPU experiment](../examples/ddp_normalization.py) from the repository root with a PyTorch build that includes Gloo.

```sh
python examples/ddp_normalization.py
```

Both ranks participate in every backward pass. With weights initialized to one, each sample contributes a gradient of `2*x²`. All four samples together contribute 60, so their global mean is 15.

| Samples on rank 0 | Samples on rank 1 | DDP over local means | DDP with global count |
| --- | --- | ---: | ---: |
| 1 | 2, 3, 4 | 10.666667 | 15 |
| 1, 2 | 3, 4 | 15 | 15 |

Each rank checks its gradient against an independent calculation. The example assumes default DDP reduction, positive local sample counts and the same number of synchronized steps. For a token loss, count the tokens that actually contributed to its numerator.
