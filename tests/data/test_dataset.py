import numpy as np

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.utils.data.dataset import Dataset, TensorDataset


class ExampleDataset(Dataset):
    def __init__(self) -> None:
        self.values = list(range(10))

    def __getitem__(self, index: int):
        return self.values[index]

    def __len__(self) -> int:
        return len(self.values)


def test_dataset_base_and_custom_dataset() -> None:
    dataset = ExampleDataset()
    assert len(dataset) == 10
    assert dataset[3] == 3


def test_tensor_dataset_reads_tensors_and_checks_row_count() -> None:
    features = Tensor([[1.0], [2.0], [3.0]])
    labels = np.array([0, 1, 0], dtype=np.int64)
    dataset = TensorDataset(features, labels)

    feature, label = dataset[1]
    np.testing.assert_array_equal(feature.data, [2.0])
    assert label.item() == 1
    assert feature.requires_grad is False

    with np.testing.assert_raises(ValueError):
        TensorDataset(Tensor([[1.0], [2.0]]), Tensor([0.0, 1.0, 2.0]))