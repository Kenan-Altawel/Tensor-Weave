from KenanMiniNN.ops.activation import ReLU, Sigmoid, Softmax, Tanh


def relu(value):
    return ReLU()(value)


def sigmoid(value):
    return Sigmoid()(value)


def tanh(value):
    return Tanh()(value)


def softmax(value, dim=-1):
    return Softmax(dim=dim)(value)


__all__ = ["relu", "sigmoid", "tanh", "softmax"]