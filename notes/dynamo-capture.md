# Count the graphs behind one Python callable

A graph break interrupts capture within a Python invocation. A guard failure re-enters compilation on a later invocation whose assumptions differ. Record the graph modules received by a debugging backend to distinguish them. Returning `gm.forward` isolates capture from code generation.

```python
import torch

graphs = []
def record(gm, example_inputs):
    graphs.append(gm)
    return gm.forward

def smooth(x):
    return x.sin() + x.cos()

compiled = torch.compile(smooth, backend=record, dynamic=False, fullgraph=True)
for n, count in [(3, 1), (3, 1), (5, 2)]:
    x = torch.arange(n, dtype=torch.float32)
    torch.testing.assert_close(compiled(x), smooth(x))
    assert len(graphs) == count

@torch.compiler.disable
def external_step(x):
    return x + 1

def split(x):
    return external_step(x.sin()).cos()

x = torch.arange(4, dtype=torch.float32)
before = len(graphs)
torch.testing.assert_close(torch.compile(split, backend=record)(x), split(x))
assert len(graphs) >= before + 2
torch.compiler.reset()  # Run the strict capture from a cold frame cache.
try:
    torch.compile(split, backend=record, fullgraph=True)(x)
except torch._dynamo.exc.Unsupported:
    pass
else:
    raise AssertionError("full graph capture should reject the disabled region")
```

Here the repeated three-element input reuses the first specialization. The disabled Python call creates two compilable regions within one invocation. The strict check starts with a fresh compile cache so that regions from the permissive run cannot mask the break. Use `TORCH_LOGS="graph_breaks,recompiles"` to locate the corresponding source line or failed guard in a larger workload. The number of captured graphs measures specialization behaviour; benchmark the intended optimized backend separately.

[Archived Dynamo bytecode readings](https://github.com/BBuf/how-to-learn-deep-learning-framework/blob/c6b23da263099b5fe8cfbb63695678c9d75a5b62/README.md#L28-L31) · [PyTorch graph break troubleshooting](https://docs.pytorch.org/docs/2.15/user_guide/torch_compiler/compile/programming_model.fullgraph_true.html) · [torch.compile](https://docs.pytorch.org/docs/2.15/generated/torch.compile.html)
