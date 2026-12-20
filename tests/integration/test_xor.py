import numpy as np

from KenanMiniNN import Tensor
from KenanMiniNN.nn import Linear, ReLU, Sequential
from KenanMiniNN.nn.modules.loss import MSELoss
from KenanMiniNN.optim import SGD


def test_xor_network_learns() -> None:
    np.random.seed(0)
    model = Sequential(
        Linear(2, 4),
        ReLU(),
        Linear(4, 1),
    )
    optimizer = SGD(model.parameters(), lr=0.1)
    inputs = Tensor([[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]])
    targets = Tensor([[0.0], [1.0], [1.0], [0.0]])

    final_loss = None
    for _ in range(3000):
        optimizer.zero_grad()
        loss = MSELoss()(model(inputs), targets)
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    predictions = model(inputs).data
    assert final_loss is not None
    assert final_loss < 0.02
    assert np.count_nonzero(predictions > 0.5) == 2