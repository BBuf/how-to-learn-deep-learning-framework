# Reading the framework archives in December 2026

The [January–March 2024 reading list](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md) is the original subject index. It preserves the authors' Chinese titles and links to Zhihu, WeChat, CNBlogs and personal sites. Start there if a translated title or a moved article is hard to find.

| Question | Starting material | What to follow in code |
| --- | --- | --- |
| Who owns a tensor's storage? | [PyTorch tensor views, allocator and memory snapshot articles](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#pytorch) | Separate a view's size, stride and offset from the allocation containing its values. Distinguish live allocations from cached capacity. |
| How does a Python operator become a kernel? | [BBuf's walkthrough of a OneFlow tensor operation](https://cloud.tencent.com/developer/article/1942121) | Follow ReLU through its functor and interpreter. Inspect the kernel registration and its device/dtype predicate before picking a backend implementation. |
| What does a distributed graph execute? | [Zhou Zekai, From Job to Plan](https://www.cnblogs.com/zzk0/p/15222259.html) | A logical graph describes operators and tensors. Look in the generated plan for device placement, physical tasks and registers carrying values between them. |
| Which Python behavior does a compiler capture? | [Original TorchScript, Dynamo and AOTAutograd readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#pytorch) | Decide whether you need an eager interpreter, a compiler that can fall back to Python, or a complete graph for deployment. |

## Select a baseline before debugging

As of **December 8, 2026**, PyTorch published 2.15.0 on October 28. The release team announced it would skip 2.15.1. Its December 1 announcement made 2.16 **RC1** available for testing. Use the 2.15 source tag for release examples below and record the exact build separately when reporting an implementation difference. [2.15 release blog](https://pytorch.org/blog/pytorch-2-15-release-blog/) · [Patch decision](https://dev-discuss.pytorch.org/t/no-pytorch-2-15-1-release/3536) · [2.16 RC1](https://dev-discuss.pytorch.org/t/pytorch-2-16-branch-cut-is-complete-and-rc1-is-produced-for-pytorch/3602)

```python
import torch

print("wheel", torch.__version__, "build commit", torch.version.git_version)
print("CUDA build", torch.version.cuda, "CUDA available", torch.cuda.is_available())
```

For OneFlow, the published [v1.0.0 release](https://github.com/Oneflow-Inc/oneflow/releases/tag/v1.0.0) dates to March 2024. Use [the release source](https://github.com/Oneflow-Inc/oneflow/tree/2491c5bc1a8e035ad602daf88e680d522da67f95) to investigate that version. The [master snapshot](https://github.com/Oneflow-Inc/oneflow/tree/25c8978c1c8b1371ef6aa4187dae4495bd233c35) inspected on December 8 includes later changes. A local wheel may target a different commit or accelerator. Record its version and platform before comparing outputs or following an old source path.
