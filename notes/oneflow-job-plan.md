# Read a physical OneFlow plan by register ID

Zhou Zekai's [Job-to-Plan article](https://www.cnblogs.com/zzk0/p/15222259.html) explains why dependencies are implicit in the register descriptors. In the pinned compiler, tasks first produce and consume registers. After ordering, the compiler serializes task nodes using a thread pool. Reconstruct edges from IDs; the position of a task in the serialized list carries no scheduling guarantee. [Compiler](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/job/compiler.cpp#L30-L94)

`Plan.task` contains `TaskProto` records. Each producer maps an output name to a descriptor carrying a globally usable register descriptor ID within the plan. Each consumer maps input names to lists of IDs. A descriptor can have several consumers. Task ID identifies an execution task; machine ID and thread ID locate it; multiple tasks can represent work for the same logical operator. [Plan schema](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/job/plan.proto) · [Task fields](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/job/task.proto) · [Register descriptor](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/register/register_desc.proto)

For a complete plan converted with protobuf's `MessageToDict(plan, preserving_proto_field_name=True)`, pass its `task` list to the function below. Protobuf JSON renders 64-bit integers as strings. The fixture contains just the fields used by the join.

```python
def edges(tasks):
    produced = {}
    for task in tasks:
        for port, desc in task.get("produced_regst_desc", {}).items():
            key = int(desc["regst_desc_id"])
            if key in produced:
                raise ValueError(f"duplicate register producer {key}")
            produced[key] = (int(task["task_id"]), port)
    for task in tasks:
        for port, refs in task.get("consumed_regst_desc_id", {}).items():
            for value in refs.get("regst_desc_id", []):
                key = int(value)
                if key not in produced:
                    raise ValueError(f"missing producer for register {key}")
                yield (*produced[key], key, int(task["task_id"]), port)

source = {"task_id": "7", "produced_regst_desc": {"out": {"regst_desc_id": "81"}}}
def sink(task):
    return {"task_id": task, "consumed_regst_desc_id": {"in": {"regst_desc_id": ["81"]}}}

assert sorted(edges([sink("13"), source, sink("11")])) == [
    (7, "out", 81, 11, "in"), (7, "out", 81, 13, "in")]
try:
    list(edges([sink("11")]))
except ValueError as error:
    assert "missing producer for register 81" in str(error)
else:
    raise AssertionError("dangling input")
```

A rank-filtered dump can legitimately omit the other end of an edge. Join the full plan first and then filter by machine for presentation. For memory analysis, inspect whether the descriptor is data or control before attributing tensor bytes to it.
