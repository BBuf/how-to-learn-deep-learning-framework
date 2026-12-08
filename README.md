# how-to-learn-deep-learning-framework

Learning notes for deep learning framework internals.

This repository collects resources and notes about PyTorch, OneFlow, TorchScript, distributed training, autograd, memory management, operator development, and framework-level performance optimization.

## Focus Areas

- PyTorch internals: autograd, CUDA extension, data loading, memory management, AMP, TorchScript, Dynamo, AOTAutograd, and performance tuning.
- OneFlow internals: execution model, operators, distributed tensors, runtime, VM, and CUDA kernels.
- ML systems engineering: framework architecture, operator implementation, and training/runtime optimization.

## Learning guides

- [Where to start and which release to read](notes/reading-map.md) — find the historical articles and choose a reproducible source baseline.

### PyTorch tensors, differentiation and training

- [Tensor views, offsets and implicit copies](notes/tensor-storage.md) — predict which transformations share a storage allocation.
- [Reverse-mode differentiation across a branch](notes/autograd-vjp.md) — check a non-scalar backward pass and leaf gradient accumulation by hand.
- [Grad-CAM without module backward hooks](notes/grad-cam.md) — capture one activation and verify the selected class's gradient weights.
- [Shard an iterable input across workers and ranks](notes/iterable-sharding.md) — detect omissions and duplicates by sample ID.
- [Inspect module state and take a durable snapshot](notes/module-state.md) — distinguish optimizer parameters, buffers and storage aliases.
- [Activation checkpointing under stochastic layers](notes/activation-checkpoint.md) — compare outputs and gradients with the same RNG state.
- [Trace autocast, gradient scaling and clipping](notes/amp-precision.md) — verify the effective-batch gradient and the scale at each operation.
- [Normalize uneven DDP batches by global sample count](notes/ddp-normalization.md) — test two real Gloo ranks against a single global loss.
- [Check AdamW resume with stochastic layers](notes/optimizer-resume.md) — test optimizer moments and RNG continuity over multiple steps.
- [Reconcile a CUDA allocator snapshot](notes/memory-accounting.md) — separate live, stream-pending and reusable bytes on a single GPU.

### PyTorch capture, export and extensions

- [Inspect graph breaks and guard-triggered recompilation](notes/dynamo-capture.md) — count captured graphs and compare eager values before choosing a backend.
- [Move a traced model to an export shape contract](notes/export-shapes.md) — check which inputs a saved graph is allowed to accept.
- [Register a differentiable operator with a fake kernel](notes/custom-operator.md) — use opcheck for integration and gradcheck for mathematical accuracy.

### OneFlow internals

- [Follow a OneFlow ReLU through dispatch](notes/oneflow-dispatch.md) — locate the first layer that can explain a shape, locality or backend error.
- [Reconstruct a global matmul from its SBP layout](notes/oneflow-sbp.md) — tell when a shard is final and when a reduction must precede a nonlinearity.
- [Read a compiled OneFlow plan by register ID](notes/oneflow-job-plan.md) — reconstruct fan-out edges independent of task serialization order.
- [Debug a gather across distributed table shards](notes/oneflow-gather.md) — check index rank, shard offsets and repeated IDs against a dense lookup.
- [Audit OneEmbedding lookups after a restore](notes/oneflow-embedding.md) — distinguish request positions from keys and restore historical hits and misses.
- [Verify fold and unfold operator alignment](notes/oneflow-fold.md) — detect silently dropped overlaps and incorrect backward accumulation.

### MindSpore inference

- [Check incremental inference with MindSpore cache metadata](notes/mindspore-kv-cache.md) — match full-prefix attention across interleaved requests, page boundaries and slot reuse.

## Related Repositories

- CUDA and GPU optimization: https://github.com/BBuf/how-to-optim-algorithm-in-cuda
- Deep learning compiler notes: https://github.com/BBuf/tvm_mlir_learn

## Status

The historical reading lists remain available. New public-facing guides are written in English and identify the release or source revision they describe.

## Star History

[![Star History Chart](https://star-history.dera.page/svg?repos=BBuf/how-to-learn-deep-learning-framework&type=Date)](https://star-history.dera.page/#BBuf/how-to-learn-deep-learning-framework&Date)
