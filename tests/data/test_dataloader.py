import numpy as np

from KenanMiniNN.autograd.tensor import Tensor
from KenanMiniNN.utils.data.dataloader import DataLoader
from KenanMiniNN.utils.data.dataset import TensorDataset
from KenanMiniNN.utils.data.sampler import RandomSampler, SequentialSampler


def test_dataloader_batch_size_last_batch_and_drop_last() -> None:
    dataset = TensorDataset(
        Tensor(np.arange(10, dtype=np.float32).reshape(10, 1)),
        np.arange(10, dtype=np.int64),
    )

    loader = DataLoader(dataset, batch_size=3)
    batches = list(loader)

    assert len(loader) == 4
    assert [batch[0].shape[0] for batch in batches] == [3, 3, 3, 1]
    assert batches[0][1].data.dtype == np.dtype(np.int64)
    assert all(feature.requires_grad is False for feature, _ in batches)

    dropped = DataLoader(dataset, batch_size=3, drop_last=True)
    assert len(dropped) == 3
    assert all(feature.shape[0] == 3 for feature, _ in dropped)


def test_sequential_and_random_samplers() -> None:
    sequential = SequentialSampler(10)
    random = RandomSampler(10)

    assert list(sequential) == list(range(10))
    assert sorted(random) == list(range(10))


def test_shuffle_reuses_loader_and_covers_every_sample() -> None:
    dataset = TensorDataset(
        Tensor(np.arange(10, dtype=np.float32).reshape(10, 1)),
        np.arange(10, dtype=np.int64),
    )
    loader = DataLoader(dataset, batch_size=3, shuffle=True)

    first_epoch = [
        int(label)
        for _, labels in loader
        for label in labels.data.reshape(-1)
    ]
    second_epoch = [
        int(label)
        for _, labels in loader
        for label in labels.data.reshape(-1)
    ]

    assert sorted(first_epoch) == list(range(10))
    assert sorted(second_epoch) == list(range(10))