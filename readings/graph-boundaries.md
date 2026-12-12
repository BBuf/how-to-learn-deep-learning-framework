# What changes when a graph breaks?

Start with the CPU example, then pick a reading path below. A backend invocation
lets you inspect the graph that Dynamo captured. A GPU trace tells you which
kernels the runtime launched. You need different evidence for each question.

## Run the experiment

From the repository root, with PyTorch installed, run
`python examples/dynamo_regions.py`. The [example](../examples/dynamo_regions.py)
records FX graphs and returns their Python forward functions. It compares both
the output and the input gradient against eager PyTorch. The gradient is weighted
by output position so a transpose with the wrong element order is visible.

| Input rows, fixed width 5 | 3 | 7 | 11 |
| --- | ---: | ---: | ---: |
| Cumulative captures with a single region | 1 | 1 | 1 |
| Cumulative captures with a deliberate break | 2 | 2 | 2 |

These were the CPU observations with PyTorch 2.15.0 and `dynamic=True`.
The first graph contained `sin → add → transpose → reshape`. Inserting an
explicit break after the addition split the same work across two graphs on
the first call. Changing the row count twice added no captures in this run.

Run `python examples/dynamo_regions.py --static` in a fresh process. With
`dynamic=False` on the same build the counts were 1, 2, 3 for the intact
function and 2, 4, 6 for the interrupted one. Compare the cumulative counts with
the logs from `TORCH_LOGS="graph_breaks,recompiles" python examples/dynamo_regions.py`.
Find the line that requested a break, then look for a guard failure on a later
call. A new specialization of an existing region and a new region within a call
can both increase the count. The recording backend does no Inductor lowering.
Do not infer kernel count or speedup from these numbers.

## When a Python operation splits a graph

1. [Introducing debug-graph-breaks: A Skill for Torch Compile Debugging](https://docs.pytorch.org/devlogs/dynamo/2026-05-15-debug-graph-breaks-skill/) (May 15). Reduce the failure to one function and identify the first unsupported operation before changing the model. Keep the eager comparison when testing a proposed fix.
2. [Nested Graph Breaks: May 2026 Update](https://docs.pytorch.org/devlogs/dynamo/2026-05-13-dynamo-nested-graph-breaks-update/) (May 13). Move the deliberate break into a helper. Draw the caller and callee regions you expect to resume. Compare the observed boundaries with the nested case in this report.
3. [Toward Agent-Friendly Dynamo: Mirroring CPython Semantics](https://docs.pytorch.org/devlogs/dynamo/2026-05-13-agent-friendly-dynamo/) (May 13). For a Python operation that falls back to eager, identify the CPython protocol involved. Follow one slot through dispatch before proposing a special case in Dynamo.

## When the graph survives but the shape changes

4. [ShapesSpec: A Unified, Descriptive Dynamic-Shapes API](https://docs.pytorch.org/devlogs/dynamic_shapes/2026-06-24-shapes-spec/) (June 24). Write down which dimensions may vary and which must agree. Distinguish what the example inputs reveal from constraints an exported program should enforce.
5. [Stop Passing Raw SymInts to FX Graph Nodes](https://docs.pytorch.org/devlogs/dynamic_shapes/2026-07-10-materialize-symints/) (July 10). Trace how a symbolic size, stride or storage offset becomes an FX dependency. Check whether a later pass can still identify the tensor that supplied that value.

## When moving data stalls execution

6. [Host-to-device syncs are bad too](https://docs.pytorch.org/devlogs/eager/2026-08-11-hidden-h2d-sync/) (August 11). Inspect the index expression `x[:, (0, 2, 3)]`. Identify where the index originates and look for a host-to-device copy in a trace before blaming the gather kernel.
7. [Pinned memory: what it is for, and why nobody gives it back](https://docs.pytorch.org/devlogs/eager/2026-08-09-pinned-memory-allocator/) (August 9). Draw the lifetime of the source allocation for an asynchronous copy. Mark the last Python reference and the event that makes the block safe to reuse.

## When the workload spans layers or devices

8. [Local Compile in TorchTitan](https://docs.pytorch.org/devlogs/distributed/2026-12-10-local-compile-in-torchtitan/) (December 10). Compare the small regions around norms, gates and residual additions with the whole function captured above. Which operations should stay outside the region, and what does that choice cost?
9. [Making MXFP8 Work in TorchTitan](https://docs.pytorch.org/devlogs/distributed/2026-11-12-mxfp8-in-torchtitan/) (November 12). Follow the quantized weight from one pipeline microbatch to the next. Mark the FSDP lifecycle event that controls reuse, then check how the gate and up projections are sharded.
10. [Achieving SOTA NVFP4 Inference in vLLM with TorchInductor's NVGEMM CuTeDSL Backend](https://docs.pytorch.org/devlogs/inductor/2026-11-24-nvgemm-nvfp4-vllm/) (November 24). Separate the GEMM choice from end-to-end latency. Before transferring the result, match the GPU, batch size, quantization format and baseline backend.

The last five readings cover effects outside the CPU experiment. Their authors'
hardware measurements apply to the configurations in the linked reports.
