"""Index fixed-size result columns without exposing variable-length storage."""

from copy import copy
from math import prod

import numpy as np


def offsets(rows):
    return np.cumsum([0, *(len(row) for row in rows)], dtype=np.intp)


class ResultBatch:
    def __init__(self, shape):
        self._indices = np.arange(prod(shape)).reshape(shape)

    @property
    def shape(self):
        """Collection axes only; scalar indexing removes the selected axis."""
        return self._indices.shape

    def __len__(self):
        return len(self._indices)

    def __getitem__(self, key):
        indices = self._indices[key]
        if np.ndim(indices) == 0:
            return self._item(int(indices))
        view = copy(self)
        view._indices = indices
        return view


def column(name):
    def get(batch):
        values = getattr(batch, name)
        return None if values is None else values[batch._indices]

    return property(get)
