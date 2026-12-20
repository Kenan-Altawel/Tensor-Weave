import numpy as np

from KenanMiniNN.nn import Conv2d, Linear, ReLU, Sequential
from KenanMiniNN.nn.modules.flatten import Flatten
from KenanMiniNN.nn.modules.pooling import MaxPool2d
from KenanMiniNN.nn.modules.loss import CrossEntropyLoss
from KenanMiniNN.optim import SGD
from KenanMiniNN.utils.data import TensorDataset, DataLoader
from KenanMiniNN import Tensor


def make_line_dataset(samples_per_class: int = 40):
    images = []
    labels = []
    rng = np.random.default_rng(7)
    for label in range(2):
        for _ in range(samples_per_class):
            image = rng.uniform(0.0, 0.08, size=(6, 6))
            row_or_column = rng.integers(0, 6)
            if label == 0:
                image[row_or_column, :] = 1.0
            else:
                image[:, row_or_column] = 1.0
            images.append(image)
            labels.append(label)
    return TensorDataset(
        Tensor(np.asarray(images, dtype=np.float32)[:, None, :, :]),
        np.asarray(labels, dtype=np.int64),
    )


def test_small_cnn_learns_horizontal_and_vertical_lines() -> None:
    np.random.seed(7)
    train = make_line_dataset(35)
    test = make_line_dataset(15)
    model = Sequential(
        Conv2d(1, 4, kernel_size=3, padding=1),
        ReLU(),
        MaxPool2d(kernel_size=2, stride=2),
        Flatten(start_dim=1),
        Linear(4 * 3 * 3, 2),
    )
    optimizer = SGD(model.parameters(), lr=0.05)
    loader = DataLoader(train, batch_size=16, shuffle=True)

    for _ in range(40):
        for features, labels in loader:
            optimizer.zero_grad()
            loss = CrossEntropyLoss()(model(features), labels)
            loss.backward()
            optimizer.step()

    correct = 0
    for features, labels in DataLoader(test, batch_size=30):
        predictions = model(features)
        predicted = np.argmax(predictions.data, axis=1)
        correct += int(np.sum(predicted == labels.data))
    accuracy = correct / len(test)
    assert accuracy >= 0.95