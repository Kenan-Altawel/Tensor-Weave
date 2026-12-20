import numpy as np

from KenanMiniNN import Tensor, manual_seed
from KenanMiniNN.models import VGG
from KenanMiniNN.nn import CrossEntropyLoss
from KenanMiniNN.optim import SGD


def test_vgg_overfits_small_batch() -> None:
    np.random.seed(123)
    manual_seed(123)
    model = VGG(
        config=[4, "M"],
        in_channels=1,
        num_classes=2,
        input_size=(4, 4),
        batch_norm=False,
        dropout_p=0.0,
    )

    images = np.zeros((4, 1, 4, 4), dtype=np.float32)
    images[0, 0, 1, :] = 1.0
    images[1, 0, 2, :] = 1.0
    images[2, 0, :, 1] = 1.0
    images[3, 0, :, 2] = 1.0
    inputs = Tensor(images)
    labels = Tensor([0, 0, 1, 1], dtype=np.int64)
    criterion = CrossEntropyLoss()
    optimizer = SGD(model.parameters(), lr=0.1)

    initial_loss = criterion(model(inputs), labels).item()
    for _ in range(100):
        optimizer.zero_grad()
        loss = criterion(model(inputs), labels)
        loss.backward()
        optimizer.step()
    final_loss = criterion(model(inputs), labels).item()

    assert final_loss < initial_loss * 0.2
    assert final_loss < 0.1