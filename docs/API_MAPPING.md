# API Mapping

Step 03 currently exposes the following Tensor foundation APIs:

| PyTorch-style name | KenanMiniNN name | Implementation |
|---|---|---|
| `torch.Tensor` | `KenanMiniNN.Tensor` | `KenanMiniNN/autograd/tensor.py` |
| `torch.tensor` | `KenanMiniNN.tensor` | `KenanMiniNN/factory.py` |
| `torch.zeros` | `KenanMiniNN.zeros` | `KenanMiniNN/factory.py` |
| `torch.ones` | `KenanMiniNN.ones` | `KenanMiniNN/factory.py` |
| `torch.randn` | `KenanMiniNN.randn` | `KenanMiniNN/factory.py` |
| `torch.manual_seed` | `KenanMiniNN.manual_seed` | `KenanMiniNN/_random.py` |
| `Tensor.data` | `Tensor.data` | NumPy array stored by `Tensor` |
| `Tensor.grad` | `Tensor.grad` | Accumulated leaf gradient stored as a `Tensor` |
| `Tensor.backward()` | `Tensor.backward()` | Iterative autograd engine; `create_graph=True` retains the forward graph |
| `Tensor.grad_fn` | `Tensor.grad_fn` | Alias for `Tensor.creator` |
| `Tensor.requires_grad` | `Tensor.requires_grad` | Stored gradient-tracking flag |
| `Tensor.is_leaf` | `Tensor.is_leaf` | Derived from whether `creator` is absent |
| `torch.autograd.Function` | `KenanMiniNN.autograd.Function` | `KenanMiniNN/autograd/function.py` |
| `torch.autograd.is_grad_enabled` | `KenanMiniNN.autograd.is_grad_enabled` | `KenanMiniNN/autograd/grad_mode.py` |
| `torch.autograd.set_grad_enabled` | `KenanMiniNN.autograd.set_grad_enabled` | `KenanMiniNN/autograd/grad_mode.py` |
| Addition Function | `KenanMiniNN.ops.Add` | `KenanMiniNN/ops/arithmetic.py` |
| Multiplication Function | `KenanMiniNN.ops.Mul` | `KenanMiniNN/ops/arithmetic.py` |

Tensor arithmetic operator overloads and broadcasting are implemented.
Differentiable shape operations are implemented. `no_grad`, `enable_grad`,
and grad-mode contexts control graph recording; `create_graph=True` supports
higher-order gradients.

## Neural-network modules

| PyTorch-style name | KenanMiniNN name | Implementation |
|---|---|---|
| `torch.nn.Parameter` | `KenanMiniNN.Parameter` | `KenanMiniNN/nn/parameter.py` |
| `torch.nn.Module` | `KenanMiniNN.Module` | `KenanMiniNN/nn/module.py` |
| `Module.parameters()` | `Module.parameters()` | Registered parameters, with shared weights yielded once |
| `Module.named_parameters()` | `Module.named_parameters()` | Parameter names for the module tree |
| `Module.children()` | `Module.children()` | Direct child modules |
| `Module.modules()` | `Module.modules()` | Module tree traversal |
| `Module.train/eval` | `Module.train/eval` | Recursive training-state update |
| `Module.state_dict/load_state_dict` | `Module.state_dict/load_state_dict` | Basic parameter and buffer copying |

### Module containers

| PyTorch-style name | KenanMiniNN name | Implementation |
|---|---|---|
| `torch.nn.ModuleList` | `KenanMiniNN.ModuleList` | `KenanMiniNN/nn/modules/container.py` |
| `torch.nn.Sequential` | `KenanMiniNN.Sequential` | `KenanMiniNN/nn/modules/container.py` |

### Linear and activation modules

| PyTorch-style name | KenanMiniNN name | Implementation |
|---|---|---|
| `torch.nn.Linear` | `KenanMiniNN.Linear` | `KenanMiniNN/nn/modules/linear.py` |
| `torch.nn.ReLU` | `KenanMiniNN.ReLU` | `KenanMiniNN/nn/modules/activation.py` |
| `torch.nn.Sigmoid` | `KenanMiniNN.Sigmoid` | `KenanMiniNN/nn/modules/activation.py` |
| `torch.nn.Tanh` | `KenanMiniNN.Tanh` | `KenanMiniNN/nn/modules/activation.py` |
| `torch.nn.Softmax` | `KenanMiniNN.Softmax` | `KenanMiniNN/nn/modules/activation.py` |

### Loss functions

| PyTorch-style name | KenanMiniNN name | Implementation |
|---|---|---|
| `torch.nn.MSELoss` | `KenanMiniNN.MSELoss` | `KenanMiniNN/nn/modules/loss.py` |
| `torch.nn.CrossEntropyLoss` | `KenanMiniNN.CrossEntropyLoss` | `KenanMiniNN/nn/modules/loss.py` |
