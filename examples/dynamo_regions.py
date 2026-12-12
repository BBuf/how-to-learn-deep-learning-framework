"""Inspect Dynamo graph boundaries on CPU without timing the Python backend."""

import argparse

import torch


def region(x):
    return (x.sin() + 1).transpose(0, 1).reshape(-1)


def interrupted(x):
    y = x.sin() + 1
    torch._dynamo.graph_break()
    return y.transpose(0, 1).reshape(-1)


def inspect(fn, dynamic):
    captures = []

    def record(graph, example_inputs):
        captures.append([str(n.target) for n in graph.graph.nodes if n.op.startswith("call_")])
        return graph.forward

    compiled = torch.compile(fn, backend=record, fullgraph=fn is region, dynamic=dynamic)
    for rows in (3, 7, 11):
        x = torch.arange(rows * 5, dtype=torch.float32).reshape(rows, 5).requires_grad_()
        eager = region(x)
        actual = compiled(x)
        torch.testing.assert_close(actual, eager)
        upstream = torch.arange(actual.numel(), dtype=x.dtype)
        (expected_grad,) = torch.autograd.grad(eager, x, upstream)
        (actual_grad,) = torch.autograd.grad(actual, x, upstream)
        torch.testing.assert_close(actual_grad, expected_grad)
        print(fn.__name__, tuple(x.shape), "captures so far", len(captures))
    if not captures:
        raise RuntimeError("No FX graph was captured. Check whether Dynamo is enabled.")
    for index, ops in enumerate(captures, 1):
        print(f"  graph {index}", " -> ".join(ops))
    return captures


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--static", action="store_true", help="Specialize on input sizes")
    args = parser.parse_args()
    print(torch.__version__)
    inspect(region, dynamic=not args.static)
    split = inspect(interrupted, dynamic=not args.static)
    if len(split) < 2:
        raise RuntimeError("The deliberate break did not produce separate captures.")
