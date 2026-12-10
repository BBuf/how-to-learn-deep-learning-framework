# Framework internals on Zhihu

Pick the object you want to trace: an operator call, a block of GPU memory, a gradient bucket, or a sharded parameter. The linked articles are in Chinese. Several follow older releases closely, including PyTorch 1.13 and OneFlow 0.8.0. Use their version when comparing class names or running a code example.

## PyTorch operators and automatic differentiation

- [【Pytorch 源码 Detail 系列】Pytorch 中 dispatch 机制及其实现](https://zhuanlan.zhihu.com/p/386876377) — Follow an operator handle to its dispatch table and kernel function. The diagrams show where dispatch keys enter the lookup.
- [pytorch算子实现流程分析（持续更新）](https://zhuanlan.zhihu.com/p/647196246) — Follow Linear, ReLU and pooling from their Python interfaces into ATen. The Linear example shows why searching the repository for an operator name can miss the generated entry point.
- [PyTorch源码学习-6](https://zhuanlan.zhihu.com/p/689520605) — Start at convolution in ATen and follow the generated wrappers back to the native operator declarations. A second example follows the foreach multiply operator.
- [PyTorch源码学习系列 - 4. Autograd](https://zhuanlan.zhihu.com/p/578554535) — Connect an operator's forward kernel to its derivative, then follow the resulting graph into the autograd engine.
- [Pytorch 如何实现反向传播 (2) —— 引擎静态结构](https://zhuanlan.zhihu.com/p/1902478159024193745) — Track a pending backward dependency through GraphTask, NodeTask and the worker queue. Useful for understanding when a branch is ready to execute.
- [PyTorch 编译优化: Compiled Autograd](https://zhuanlan.zhihu.com/p/684417874) — Work through the early Compiled Autograd examples to see where gradient accumulation and backward hooks become visible during capture.
- [Pytorch这类框架二阶梯度内部是怎么实现的？（元算的回答）](https://www.zhihu.com/question/286121252/answer/2016649902038480666) — Use a WGAN gradient penalty to see why the first derivative needs its own differentiable graph before a second backward pass.

## GPU memory and the input pipeline

- [PyTorch显存管理介绍与源码解析（一）](https://zhuanlan.zhihu.com/p/680769942) — Walk through PyTorch 1.13's segments, block splitting, coalescing and stream events. Match the allocator's decisions to a memory snapshot.
- [PyTorch显存管理介绍与源码解析（二）](https://zhuanlan.zhihu.com/p/681651660) — Read DeviceCachingAllocator alongside an extracted, independently runnable allocator. Use the small-allocation and fragmentation examples to check the block-pool logic.
- [PyTorch显存管理介绍与源码解析（三）](https://zhuanlan.zhihu.com/p/692614846) — Follow an expandable segment from virtual address reservation to physical mapping, then inspect how the allocator tracks block use across streams.
- [pytorch源码学习02 dataloader极简通关](https://zhuanlan.zhihu.com/p/690792162) — Trace the single-process path from an iterator to a dataset fetcher and collate function. This is a short baseline before introducing workers.
- [pytorch源码学习01 MultiProcessingDataLoader的复杂逻辑](https://zhuanlan.zhihu.com/p/689868010) — Follow indices, worker results and pinned batches across their queues. The shutdown path shows how the main process, worker processes and pinning thread exit.

## Distributed tensors and sharded training

- [图解大模型训练之：数据并行上篇（DP, DDP与ZeRO）](https://zhuanlan.zhihu.com/p/617133971) — Derive bytes transferred per rank for a ring all-reduce and identify where gradient communication can overlap with backward computation.
- [图解大模型训练之：数据并行下篇（DeepSpeed ZeRO，零冗余优化）](https://zhuanlan.zhihu.com/p/618865052) — Account for parameters, gradients and optimizer states separately. Compare which parts move or stay resident at each ZeRO stage.
- [PyTorch DDP 一次迭代的关键函数时序](https://zhuanlan.zhihu.com/p/2029577812835573923) — Follow DDP's constructor, forward bookkeeping and reducer hooks in PyTorch 2.5.0 to determine when a gradient bucket can start its collective.
- [PyTorch FSDP源码阅读](https://zhuanlan.zhihu.com/p/694086064) — In a two-rank PyTorch 2.0.1 experiment, 165 parameters become two shards of 83 elements. Locate the padding and follow flat parameter storage through forward and backward.
- [FSDP2的前向三流并行](https://zhuanlan.zhihu.com/p/1971313139116126428) — Trace copy-in, all-gather and compute streams in PyTorch 2.9. Compare forward prefetch with the gradient reduction schedule in backward.
- [从零实现 ZeRO3 / FSDP (Fully Sharded Data Parallel)](https://zhuanlan.zhihu.com/p/2030797475250972617) — Build a small FSDP unit, a buffer manager and a distributed optimizer. Follow when full parameters become available and when their storage can be reclaimed.
- [PyTorch DTensor 功能及原理源码解读](https://zhuanlan.zhihu.com/p/1986598521248438179) — Start with DeviceMesh and the Shard, Replicate and Partial placements. Connect the local tensors in the examples to the global view exposed by DTensor.
- [torchtitan：（六）分布式算子](https://zhuanlan.zhihu.com/p/1986196921543595271) — Follow ShardingPropagator through rule-based propagation and strategy enumeration. Compare communication costs for alternative layouts on a multidimensional mesh.
- [源码解读PyTorch新特性DtensorFastPath](https://zhuanlan.zhihu.com/p/2020625792548251451) — Inspect which operator-schema and sharding fields enter the C++ dispatch cache. The walkthrough explains when a local operation can skip the Python dispatch path.

## Megatron-LM and DeepSpeed

- [图解大模型训练之：张量模型并行（TP），Megatron-LM](https://zhuanlan.zhihu.com/p/622212228) — Work out row and column partitions for the MLP, attention, embedding and cross-entropy layers. The communication accounting covers forward and backward.
- [Megatron源码解读1，分布式环境初始化](https://zhuanlan.zhihu.com/p/629121480) — Follow CodeGeeX pretraining startup from torch.distributed initialization into the data, tensor and pipeline parallel process groups.
- [Megatron源码解读2，模型并行](https://zhuanlan.zhihu.com/p/634377071) — Find each shard in VocabParallelEmbedding and the row- and column-parallel linear layers. Follow the logits into vocabulary-parallel cross-entropy.
- [Megatron源码解读3，分布式混合精度训练](https://zhuanlan.zhihu.com/p/662700424) — Track mixed-precision weights and gradients through the historical optimizer wrapper, dynamic loss scaling and gradient clipping.
- [DeepSpeed-Megatron MoE并行训练（原理篇）](https://zhuanlan.zhihu.com/p/681154742) — Follow gate decisions, expert capacity and token overflow before working out the all-to-all communication in combined expert, data and tensor parallel groups.
- [DeepSpeed-Megatron MoE并行训练（源码解读篇）](https://zhuanlan.zhihu.com/p/681692152) — Compare the process groups and token dispatch in DeepSpeed MoELayer with Megatron's SwitchMLP implementation.

## OneFlow, nnScaler and MindSpore

- [如何评价开源的深度学习框架 OneFlow？（成诚的回答）](https://www.zhihu.com/question/409036335/answer/1373468192) — An early OneFlow engineer explains how actors schedule work and how SBP represents data placement. The answer links the benchmark implementation behind the original comparisons.
- [OneFlow 并行特色](https://zhuanlan.zhihu.com/p/350904800) — Read the historical consistent and mirrored views to see how the same logical computation maps onto data, model and mixed parallel execution.
- [快过HugeCTR：用OneFlow轻松实现大型推荐系统引擎](https://zhuanlan.zhihu.com/p/349521924) — Compare three placements for the wide and deep branches of a recommendation model. Follow the sparse IDs and embedding tables to see which tensors each worker needs.
- [InsightFace：用OneFlow轻松实现超大规模人脸识别模型](https://zhuanlan.zhihu.com/p/352919555) — Use a large classifier to compare OneFlow and MXNet model-parallel softmax, sparse cross-entropy and Partial FC. The article works out how communication changes with the partition.
- [从 nnScaler 到大规模训练：对分布式训练系统边界的一些理解](https://zhuanlan.zhihu.com/p/2056045172111177252) — A contributor reflects on moving automatic parallelization into production. Read the sections on testing a partition, diagnosing failures and recovering a training job.
- [如何看待 MindSpore 开源？（nopainkiller 的回答）](https://www.zhihu.com/question/383135317/answer/1110270665) — A launch-era account from the project describes how the frontend transformed Python and produced derivative graphs before the graph engine planned device execution.
- [为什么MindSpore这样设计图算融合架构](https://zhuanlan.zhihu.com/p/399665444) — A MindSpore 1.3 design retrospective. Follow a reduction with atomic accumulation and a GEMM example to see where MindIR graph transformations and AKG scheduling interact.
