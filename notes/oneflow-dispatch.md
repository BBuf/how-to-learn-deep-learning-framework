# Follow one ReLU through OneFlow

BBuf's [Tensor execution walkthrough](https://cloud.tencent.com/developer/article/1942121) starts with an expression at the Python boundary. At OneFlow revision `25c8978`, split the investigation into four questions. The same operator name can reach different interpreters and device primitives.

| Question | What to inspect | What it tells you |
| --- | --- | --- |
| Which operation did the caller request? | `ReluFunctor` builds an expression named `relu` with input `x` and output `y`. The explicit in-place branch first calls `CheckInplaceValid`, installs `x` in the output tuple and dispatches it. | If the in-place variant alone fails, inspect that validation and the tensor's autograd history first. |
| Where will it run? | `GetInterpreter` checks input locality. It selects the lazy interpreter when lazy mode is enabled. In eager mode it selects the local or global interpreter. | Record mode and input locality together. A global tensor also carries placement and SBP. |
| What output is legal? | `ReluOp` copies the input shape and dtype and offers matching splits of input and output along each axis. | Infer shape and distribution before guessing which device kernel was chosen. |
| Is there a primitive for this input? | The registered kernel asks the unary factory for `kRelu` with device type and source/destination dtypes. Its matcher tests whether the primitive exists. | To investigate a backend-specific failure, record those three values and follow the factory for that device. |

From the root of the pinned OneFlow source checkout, these searches go directly to the four stops:

```bash
rg -n 'class ReluFunctor|CheckInplaceValid' oneflow/core/functional/impl/activation_functor.cpp
rg -n 'GetInterpreter\(|LazyMode::is_enabled|return g_eager_' oneflow/core/framework/op_interpreter/op_interpreter_util.cpp
rg -n 'ReluOp::(GetSbp|InferLogicalTensorDesc|InferDataType)' oneflow/user/ops/relu_op.cpp
rg -n 'REGISTER_USER_KERNEL\("relu"\)|UnaryPrimitiveExists\(ep::primitive::UnaryOp::kRelu,' oneflow/user/kernels/activation_kernels.cpp
```

The kernel's in-place proposal allows storage reuse under the runtime's constraints. An explicit in-place request has its own observable aliasing requirements at the functional boundary. Keep both facts when explaining why two calls share storage. [Functor](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/functional/impl/activation_functor.cpp#L44-L58) · [Interpreter selection](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/core/framework/op_interpreter/op_interpreter_util.cpp#L67-L125) · [Operator inference](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/user/ops/relu_op.cpp) · [Kernel registration](https://github.com/Oneflow-Inc/oneflow/blob/25c8978c1c8b1371ef6aa4187dae4495bd233c35/oneflow/user/kernels/activation_kernels.cpp#L366-L382)
