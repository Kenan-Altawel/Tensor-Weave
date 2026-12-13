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
Differentiable transpose behavior remains covered by later shape and
autograd operations.
