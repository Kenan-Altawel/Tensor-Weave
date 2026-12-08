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
| `Tensor.grad` | `Tensor.grad` | Initialized to `None`; gradient representation is decided in Step 04 |
| `Tensor.grad_fn` | `Tensor.grad_fn` | Alias for `Tensor.creator` |
| `Tensor.requires_grad` | `Tensor.requires_grad` | Stored gradient-tracking flag |
| `Tensor.is_leaf` | `Tensor.is_leaf` | Derived from whether `creator` is absent |

Tensor arithmetic, `backward()`, and differentiable transpose behavior are not
implemented in Step 03.
