# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import os
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import torch
import torch.nn as nn

from torchgeo.datasets import AkashLISS4CR, DatasetNotFoundError

pytest.importorskip('pyarrow')


class TestAkashLISS4CR:
    @pytest.fixture(params=['test', 'train', 'val', 'test_pair'])
    def dataset(self, request: pytest.FixtureRequest) -> AkashLISS4CR:
        root = os.path.join('tests', 'data', 'akash_liss4cr')
        return AkashLISS4CR(root, split=request.param, transforms=nn.Identity())

    def test_getitem(self, dataset: AkashLISS4CR) -> None:
        x = dataset[0]
        assert isinstance(x, dict)
        for key, channels in (('image', 3), ('target', 3), ('mask', 1), ('sar', 2), ('dem', 2)):
            assert isinstance(x[key], torch.Tensor)
            assert x[key].dtype == torch.float32
            assert x[key].shape[0] == channels
            assert x[key].shape[-2:] == x['image'].shape[-2:]
        assert 0 <= x['image'].min() and x['image'].max() <= 1
        assert x['dem'][0].max() <= 1

    def test_len(self, dataset: AkashLISS4CR) -> None:
        assert len(dataset) == 4

    def test_row_groups(self, dataset: AkashLISS4CR) -> None:
        # rows 1 and 2 live in different row groups
        assert not torch.equal(dataset[1]['image'], dataset[2]['image'])

    def test_invalid_split(self) -> None:
        with pytest.raises(AssertionError):
            AkashLISS4CR(split='foo')

    def test_not_downloaded(self, tmp_path: Path) -> None:
        with pytest.raises(DatasetNotFoundError, match='Dataset not found'):
            AkashLISS4CR(tmp_path)

    def test_plot(self, dataset: AkashLISS4CR) -> None:
        x = dataset[0]
        dataset.plot(x, suptitle='Test')
        plt.close()
        x['prediction'] = x['target'].clone()
        dataset.plot(x, show_titles=False)
        plt.close()
