"""Checks for token-file sharding."""

import numpy as np
import pytest

from electron.data import TokenDataset, shard_range


def _file(tmp_path, n=1000):
    path = tmp_path / "tokens.bin"
    np.arange(n, dtype=np.uint16).tofile(path)
    return path


def test_shard_range_even_and_remainder():
    assert shard_range(1000, 0, 4) == (0, 250)
    assert shard_range(1000, 3, 4) == (750, 1000)
    assert shard_range(1002, 3, 4) == (750, 1002)  # last shard takes remainder
    with pytest.raises(ValueError):
        shard_range(1000, 4, 4)


def test_token_dataset_reads_only_its_shard(tmp_path):
    path = _file(tmp_path)
    ds = TokenDataset(path, seq_len=32, start=500, end=750)
    assert ds.n_tokens == 250
    x, y = ds.get_batch(8, "cpu")
    assert x.min() >= 500 and x.max() < 750
    assert (y - x == 1).all()
