from __future__ import annotations

import numpy as np

from KenanMiniNN.autograd.function import Function
from KenanMiniNN.autograd.grad_mode import set_grad_enabled
from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.ops.arithmetic import Add


def _topological_order(output: Tensor) -> list[Function]:
    creator = output.creator
    if not isinstance(creator, Function):
        return []

    ordered: list[Function] = []
    visited: set[Function] = set()
    stack: list[tuple[Function, bool]] = [(creator, False)]

    while stack:
        function, expanded = stack.pop()
        if expanded:
            ordered.append(function)
            continue
        if function in visited:
            continue

        visited.add(function)
        if function.released:
            raise RuntimeError("Cannot backward through a graph that has been freed")
        stack.append((function, True))
        for input_tensor in reversed(function.inputs):
            input_creator = input_tensor.creator
            if isinstance(input_creator, Function) and input_creator not in visited:
                stack.append((input_creator, False))

    return list(reversed(ordered))


def _add_gradients(left: Tensor, right: Tensor, create_graph: bool) -> Tensor:
    if create_graph:
        return Add()(left, right)
    return Tensor(
        np.add(left.data, right.data),
        dtype=np.result_type(left.data.dtype, right.data.dtype),
    )


def backward(
    output: Tensor,
    gradient: Tensor | None = None,
    retain_graph: bool = False,
    create_graph: bool = False,
) -> None:
    """Propagate gradients iteratively through the graph."""
    if not isinstance(output, Tensor):
        raise TypeError("backward can only be called on a Tensor")
    if not output.requires_grad:
        raise RuntimeError("Tensor does not require gradients")
    if gradient is None:
        if output.data.size != 1:
            raise RuntimeError(
                "A gradient must be provided for non-scalar outputs"
            )
        gradient = Tensor(
            np.ones_like(output.data),
            dtype=output.data.dtype,
        )
    elif not isinstance(gradient, Tensor):
        raise TypeError("gradient must be a Tensor")
    elif gradient.shape != output.shape:
        raise ValueError(
            f"gradient shape {gradient.shape} does not match output shape {output.shape}"
        )

    graph = _topological_order(output)
    gradients: dict[Tensor, Tensor] = {output: gradient}
    previous_grad_mode = set_grad_enabled(create_graph)
    try:
        for function in graph:
            output_tensors = [reference() for reference in function.outputs]
            output_gradients = [
                gradients.get(tensor) if tensor is not None else None
                for tensor in output_tensors
            ]
            if not any(value is not None for value in output_gradients):
                continue

            input_gradients = function.backward(*output_gradients)
            if len(input_gradients) != len(function.inputs):
                raise RuntimeError(
                    "Function.backward must return one gradient per input"
                )
            for input_tensor, input_gradient in zip(
                function.inputs, input_gradients
            ):
                if input_gradient is None or not input_tensor.requires_grad:
                    continue
                if not isinstance(input_gradient, Tensor):
                    raise TypeError("Function.backward gradients must be Tensors")
                if input_gradient.shape != input_tensor.shape:
                    raise ValueError(
                        "Function.backward returned a gradient with the wrong shape"
                    )
                existing = gradients.get(input_tensor)
                gradients[input_tensor] = (
                    input_gradient
                    if existing is None
                    else _add_gradients(existing, input_gradient, create_graph)
                )

        for tensor, tensor_gradient in gradients.items():
            if tensor.creator is not None or not tensor.requires_grad:
                continue
            leaf_gradient = (
                tensor_gradient if create_graph else tensor_gradient.detach()
            )
            tensor.grad = (
                leaf_gradient
                if tensor.grad is None
                else _add_gradients(tensor.grad, leaf_gradient, create_graph)
            )

        if not (retain_graph or create_graph):
            for function in graph:
                function.release()
    finally:
        set_grad_enabled(previous_grad_mode)