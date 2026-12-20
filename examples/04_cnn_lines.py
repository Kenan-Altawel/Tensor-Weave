import numpy as np

from KenanMiniNN import Conv2d, Linear, ReLU, Sequential, Tensor
from KenanMiniNN.nn.modules.flatten import Flatten
from KenanMiniNN.nn.modules.pooling import MaxPool2d


images = np.zeros((8, 1, 6, 6), dtype=np.float32)
labels = np.array([0, 1] * 4, dtype=np.int64)
for index in range(8):
    if labels[index] == 0:
        images[index, 0, index % 6, :] = 1.0
    else:
        images[index, 0, :, index % 6] = 1.0

model = Sequential(
    Conv2d(1, 4, kernel_size=3, padding=1),
    ReLU(),
    MaxPool2d(kernel_size=2, stride=2),
    Flatten(start_dim=1),
    Linear(4 * 3 * 3, 2),
)
print(model(Tensor(images)).shape)