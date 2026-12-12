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

Each rank checks its gradient against an independent calculation. These first two controls assume default DDP reduction, positive local sample counts and the same number of synchronized steps.

## What happens when a microbatch contains only padding?

The same script then runs an optimizer step over two microbatches. It uses 99 for padding to make a missing mask easy to detect. The table shows the values that enter the loss.

| Microbatch | Rank 0 | Rank 1 | Global valid count |
| --- | --- | --- | ---: |
| First | 1 | Empty | 1 |
| Second | Empty | 2, 3, 4 | 3 |

First sum the four local mask counts over the window and across both ranks. The result is 4. Each microbatch contributes its **sum** of valid losses multiplied by `2 / 4`. During the first microbatch, `no_sync()` encloses the forward and backward passes. The final backward triggers the usual DDP averaging. Rank 0 participates even though its final mask selects zero elements. The masked sum still has an autograd path to the weight.

The two accumulated gradients before DDP averaging are `2 × 1² × 0.5 = 1` and `2 × (2² + 3² + 4²) × 0.5 = 29`. Their average is 15. Normalizing each microbatch by its own global count and averaging the two would give `(2 + 58 / 3) / 2 ≈ 10.67`, overweighting the single token in the first microbatch.

With SGD at learning rate 0.01 the first step moves the weight from 1 to 0.85. The script then masks the **entire** next window. The global count is zero, so both processes skip the step together. This matters with momentum because a step with a zero-valued gradient could still move the weight. The script checks the following output on CPU and compares the masked gradient with single-process autograd.

```text
masked window | gradient = 15.000000 | weight = 0.850000
empty window  | step skipped | weight = 0.850000
```

The example assumes the same microbatch count per rank and the default DDP averaging rule. It requires knowing all masks before backward. A rank that stops iterating early needs a separate strategy for collective participation. [DDP no_sync documentation](https://docs.pytorch.org/docs/2.15/generated/torch.nn.parallel.DistributedDataParallel.html#torch.nn.parallel.DistributedDataParallel.no_sync)
