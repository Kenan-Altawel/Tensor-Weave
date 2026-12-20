from __future__ import annotations

from collections.abc import Iterator

from KenanMiniNN._random import _get_rng


class Sampler:
    """Base interface for producing dataset indices."""

    def __init__(self, data_source: int | object) -> None:
        self.data_source = data_source
        self.data_length = (
            data_source
            if isinstance(data_source, int)
            else len(data_source)
        )

    def __len__(self) -> int:
        return self.data_length

    def __iter__(self) -> Iterator[int]:
        raise NotImplementedError


class SequentialSampler(Sampler):
    def __iter__(self) -> Iterator[int]:
        yield from range(len(self))


class RandomSampler(Sampler):
    def __iter__(self) -> Iterator[int]:
        yield from _get_rng().permutation(len(self)).tolist()