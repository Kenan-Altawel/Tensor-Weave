# MiniNN Design Decisions

Decision log to be completed as the project is implemented.

## Step 03: Tensor foundation

- Chose a regular NumPy-backed `Tensor` wrapper rather than an `ndarray`
  subclass, keeping `.data` and autograd metadata explicit.
- Default floating inputs to `float32`, integers to `int64`, and respect an
  explicit dtype; copy input data to avoid accidental alias mutation.
- Deferred gradient representation and differentiable transpose behavior to
  later autograd/operation steps.
