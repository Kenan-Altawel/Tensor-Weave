# Step 03: Tensor Design

## Intent

Introduce the library's NumPy-backed `Tensor` as the container for numerical
data and autograd metadata. This is the first implementation step after the
architecture and hand-calculated chain-rule exercise. The goal is to make the
data model clear before operations and graph construction are added.

## Goals

- Store values in a NumPy `ndarray` exposed as `.data`.
- Establish Tensor metadata: `.grad`, `.creator` (with `.grad_fn` alias), and
  `.requires_grad`.
- Provide PyTorch-familiar inspection and leaf helpers: `shape`, `ndim`,
  `size()`, `T`, `item()`, `numpy()`, `detach()`, `requires_grad_()`,
  `is_leaf`, and a useful representation.
- Centralize dtype conversion and random generation in the package-level helper
  modules.
- Provide basic factory functions: `tensor`, `zeros`, `ones`, and `randn`.
- Keep this step small enough to test independently before implementing
  `Function` and graph construction in Step 04.

## Non-goals

- No `Tensor.forward`, arithmetic operators, or mathematical functions.
- No graph construction, backward engine, gradient calculation, or optimizer.
- No `Parameter` or neural-network layers.
- No `Tensor` subclass of `numpy.ndarray`.
- No broad attempt to reproduce the complete PyTorch Tensor API.

## Constraints and decisions

- NumPy is the only runtime dependency.
- Default floating-point inputs become `float32`; integer inputs become
  `int64`; an explicit dtype, including `float64`, is respected. This follows
  D7 in the project plan.
- Constructing a Tensor from an existing array should not mutate the caller's
  array. The implementation will use a defensive copy when necessary to
  enforce dtype conversion and avoid accidental alias mutation.
- `grad` starts as `None`. Its concrete representation is deferred until the
  Step 04 decision about Tensor-valued versus ndarray-valued gradients (D2).
- `creator` starts as `None`; `is_leaf` is derived from the absence of a
  creator. The `grad_fn` name aliases `creator`.
- Factories share the central dtype and random-state policy; `randn` uses the
  centralized generator so seeding can be added and tested consistently.
- `__array_priority__` and identity-based hashing are included as metadata/
  interoperability safeguards from D8. Mathematical and comparison operator
  behavior remains out of scope until the operator step.

## Approaches considered

1. **NumPy-backed wrapper (selected):** Keep an explicit `.data` array and
   autograd metadata on a normal Python object. This matches the assignment,
   keeps Tensor independent from math operations, and leaves room for later
   graph support.
2. **Subclass `numpy.ndarray`:** Makes array operations feel implicit, but
   blurs the required `.data` boundary and makes ownership and autograd metadata
   more difficult to reason about.
3. **Implement Tensor and math operators together:** Produces a more immediately
   usable object, but mixes Step 03 with Step 06 and makes the Tensor's storage
   responsibilities harder to test in isolation.

The wrapper approach is selected to follow the plan's separation of concerns.

## Files and validation

- `KenanMiniNN/autograd/tensor.py`: Tensor container and inspection helpers.
- `KenanMiniNN/_dtype.py`: shared dtype normalization policy.
- `KenanMiniNN/_random.py`: centralized NumPy random generator and seed entry
  point.
- `KenanMiniNN/factory.py`: tensor and basic creation functions.
- `KenanMiniNN/__init__.py`: public re-exports for the Step 03 API.
- `tests/autograd/test_tensor.py`: tests for construction, dtype, metadata,
  leaf status, helpers, factories, no `forward` method, and non-mutation of
  caller-owned arrays.

The existing NumPy baseline test must continue to pass. The Tensor-specific
tests should cover list, ndarray, and scalar inputs; integer and floating
defaults; explicit `float64`; and factory shapes. No test in this step should
depend on arithmetic or backward propagation.

## Left to the implementation

Choose concise constructor/factory signatures consistent with the existing
package style. Keep conversion behavior explicit and test edge cases, without
adding operator overloads or settling the D2 gradient representation early.
