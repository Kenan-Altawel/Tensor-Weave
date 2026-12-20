import numpy as np

from KenanMiniNN import Tensor, TensorDataset, DataLoader


features = Tensor(np.arange(10, dtype=np.float32).reshape(10, 1))
labels = np.arange(10, dtype=np.int64)
dataset = TensorDataset(features, labels)

loader = DataLoader(dataset, batch_size=3, shuffle=True)
for epoch in range(2):
    print("epoch", epoch)
    for feature_batch, label_batch in loader:
        print(feature_batch.shape, label_batch.shape)