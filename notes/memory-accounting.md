# Reconcile a CUDA allocator snapshot

For the native PyTorch CUDA allocator, `reserved` is the total size of the device's segments. Within those segments, a block can be allocated, awaiting completion of work on another stream, or inactive and available for reuse. Consequently, `reserved - allocated` includes both pending and inactive bytes. Allocation rounding also means a block's size can exceed the original request. [Archived snapshot readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L45-L55) · [Snapshot schema](https://docs.pytorch.org/docs/2.15/torch_cuda_memory.html) · [Allocator's snapshot totals](https://github.com/pytorch/pytorch/blob/31a77fc9c0a7c6fff15a1ff58c743f53b1a9d457/c10/cuda/CUDACachingAllocator.cpp#L3136-L3154)

Use `snapshot["segments"]` from a trusted in-process `torch.cuda.memory._snapshot()`. The routine below works on the plain data offline. The fixture's first device deliberately includes a pending free; a second device checks the filter.

```python
def account(segments, device):
    counts = dict(reserved=0, allocated=0, active=0, requested=0, inactive=0)
    for segment in segments:
        if segment["device"] != device:
            continue
        blocks = segment["blocks"]
        if sum(b["size"] for b in blocks) != segment["total_size"]:
            raise ValueError("incomplete segment")
        counts["reserved"] += segment["total_size"]
        for b in blocks:
            state, size = b["state"], b["size"]
            if state == "inactive":
                counts["inactive"] += size
            elif state in ("active_allocated", "active_awaiting_free"):
                counts["active"] += size
                counts["requested"] += b["requested_size"]
                if state == "active_allocated":
                    counts["allocated"] += size
            else:
                raise ValueError(f"unsupported block state: {state}")
    return counts

def block(size, requested_size, state):
    return {"size": size, "requested_size": requested_size, "state": state}

first = {"device": 0, "total_size": 4096, "blocks": [
    block(1536, 1450, "active_allocated"), block(1024, 900, "active_awaiting_free"),
    block(1536, 0, "inactive")]}
second = {"device": 1, "total_size": 2048, "blocks": [block(2048, 0, "inactive")]}
assert account([first, second], 0) == dict(
    reserved=4096, allocated=1536, active=2560, requested=2350, inactive=1536)
```

In an isolated process, compare `allocated`, `active`, `requested` and `reserved` with the corresponding `*_bytes.all.current` values from `torch.cuda.memory_stats(device)` immediately after the snapshot. Synchronizing first changes the experiment if you are specifically investigating deferred frees. Allocations made outside PyTorch's allocator, including some communication-library memory, do not appear in these totals. [Allocator backend and device-memory caveats](https://docs.pytorch.org/docs/2.15/notes/cuda.html#cuda-memory-management)

On a single GB300 with PyTorch 2.14.1+cu130, CUDA 13.0 and the native allocator, a 2 MiB live allocation plus a released 1 MiB scratch allocation yielded **22 MiB reserved, 2 MiB allocated, 2 MiB active and 2 MiB requested**. The remaining 20 MiB was inactive. All four counters matched the independent snapshot sums. One inactive block still carried its old request size, which is why the loop counts request bytes only for active blocks. These numbers describe this allocation sequence and allocator build.
