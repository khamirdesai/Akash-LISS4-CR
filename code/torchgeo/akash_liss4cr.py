# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

"""Akash-LISS4-CR dataset."""

import glob
import io
import os
from collections.abc import Callable
from typing import ClassVar

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from matplotlib.figure import Figure
from torch import Tensor

from .errors import DatasetNotFoundError
from .geo import NonGeoDataset
from .utils import Path, lazy_import, percentile_normalization


class AkashLISS4CR(NonGeoDataset):
    """Akash-LISS4-CR dataset.

    `Akash-LISS4-CR <https://huggingface.co/datasets/khamirdesai/Akash-LISS4-CR>`__ is a
    multimodal cloud-removal dataset and benchmark for the Resourcesat-2/2A LISS-IV sensor
    over North-East India, 2012--2026. Each tile pairs a cloudy LISS-IV image with a clear
    target of the same ground, co-registered Sentinel-1 radar and Copernicus GLO-30 terrain.
    The ``benchmark`` config has exact, same-date targets made by transplanting real LISS-IV
    cloud onto clear tiles; train and test share no acquisition.

    Dataset features:

    * LISS-IV green, red and NIR (B2, B3, B4) at 5.8 m, 256 x 256 px tiles on a 5 m grid
    * Sentinel-1 VV and VH backscatter and GLO-30 elevation and hillshade
    * cloud opacity of the transplanted cloud, the reference cloud mask
    * 3,008 benchmark test tiles from 46 test pairs; 166,319 training, 62,799 validation
      and 15,355 test-pair tiles in ``curated``

    Dataset format:

    * Parquet shards; every array is stored as ``.npy`` bytes

    Sample keys:

    * ``image``: cloudy LISS-IV tile, float32 [3, 256, 256] in [0, 1]
    * ``target``: clear LISS-IV tile, float32 [3, 256, 256] in [0, 1]; on ``test`` the exact,
      same-date target, on the ``curated`` splits the clear acquisition of the same ground
      on another date
    * ``mask``: cloud opacity, float32 [1, 256, 256] in [0, 1]; on ``test`` the transplanted
      cloud's opacity, the reference mask every method receives
    * ``sar``: Sentinel-1 VV and VH, float32 [2, 256, 256] in [0, 1]
    * ``dem``: elevation and hillshade, float32 [2, 256, 256] in [0, 1]

    If you use this dataset in your research, please cite the dataset and the paper:

    * https://doi.org/10.57967/hf/11073
    * Desai et al., "Akash-LISS4-CR: A Multimodal Benchmark and Reconstruction Cascade for
      Cloud Removal in High-Resolution LISS-IV Imagery", ICVGIP 2026 (ACM)

    The imagery is distributed for non-commercial use under the NRSC terms
    (Source: NRSC, ISRO/DOS).

    .. note::

       This dataset requires the following additional libraries to be installed:

       * `pyarrow <https://pypi.org/project/pyarrow/>`_ to read the Parquet shards
       * `huggingface_hub <https://pypi.org/project/huggingface-hub/>`_ to download them

    .. versionadded:: 0.9
    """

    repo_id = 'khamirdesai/Akash-LISS4-CR'
    revision = '8563a37617d490350ce3d9c70fc3ee5325155439'  # version 1.0, DOI 10.57967/hf/11073
    splits: ClassVar[dict[str, str]] = {
        'test': 'data/benchmark/test-*.parquet',
        'train': 'data/curated/train/*.parquet',
        'val': 'data/curated/validation/*.parquet',
        'test_pair': 'data/curated/test_pair/*.parquet',
    }
    rgb_bands = (2, 1, 0)  # false colour: NIR, red, green

    def __init__(
        self,
        root: Path = 'data',
        split: str = 'test',
        transforms: Callable[[dict[str, Tensor]], dict[str, Tensor]] | None = None,
        download: bool = False,
    ) -> None:
        """Initialize a new AkashLISS4CR dataset instance.

        Args:
            root: root directory where dataset can be found
            split: one of "test" (the benchmark), "train", "val" or "test_pair"
            transforms: a function/transform that takes an input sample
                and returns a transformed version
            download: if True, download dataset and store it in the root directory

        Raises:
            AssertionError: If *split* is invalid.
            DatasetNotFoundError: If dataset is not found and *download* is False.
            DependencyNotFoundError: If pyarrow is not installed.
        """
        assert split in self.splits
        self.root = root
        self.split = split
        self.transforms = transforms
        self.download = download

        self._verify()
        pq = lazy_import('pyarrow.parquet')
        self.files = sorted(glob.glob(os.path.join(root, self.splits[split])))
        self.index: list[tuple[int, int, int]] = []  # (file, row group, row)
        for f, path in enumerate(self.files):
            meta = pq.ParquetFile(path).metadata
            for g in range(meta.num_row_groups):
                self.index += [(f, g, r) for r in range(meta.row_group(g).num_rows)]
        self._cache: tuple[tuple[int, int], dict[str, list[object]]] | None = None

    def __len__(self) -> int:
        """Return the number of data points in the dataset.

        Returns:
            length of the dataset
        """
        return len(self.index)

    def __getitem__(self, index: int) -> dict[str, Tensor]:
        """Return an index within the dataset.

        Args:
            index: index to return

        Returns:
            data and label at that index
        """
        f, g, r = self.index[index]
        if self._cache is None or self._cache[0] != (f, g):
            pq = lazy_import('pyarrow.parquet')
            table = pq.ParquetFile(self.files[f]).read_row_group(g)
            self._cache = ((f, g), table.to_pydict())
        row = {k: v[r] for k, v in self._cache[1].items()}

        def arr(key: str) -> Tensor:
            return torch.from_numpy(np.load(io.BytesIO(row[key])).astype(np.float32))

        if self.split == 'test':
            # stored exactly as scored: optical in [0, 1], aux already at 256 px
            image, target, mask = arr('cloudy'), arr('target'), arr('cloud_opacity')
            sar, dem = arr('radar'), arr('terrain')
        else:
            # 10-bit DN and native 20 m aux, prepared as the paper's training code does
            image, target, mask = arr('cloudy') / 1023, arr('clear') / 1023, arr('alpha')
            size = image.shape[-2:]
            sar = F.interpolate(arr('radar')[None], size=size, mode='bilinear')[0]
            dem = F.interpolate(arr('terrain')[None], size=size, mode='bilinear')[0]
            dem[0] = (dem[0] / 1.5).clamp(0, 1)

        sample = {
            'image': image,
            'target': target,
            'mask': mask[None],
            'sar': sar,
            'dem': dem,
        }
        if self.transforms is not None:
            sample = self.transforms(sample)
        return sample

    def _verify(self) -> None:
        """Verify the integrity of the dataset."""
        if glob.glob(os.path.join(self.root, self.splits[self.split])):
            return
        if not self.download:
            raise DatasetNotFoundError(self)
        hf = lazy_import('huggingface_hub')
        hf.snapshot_download(
            self.repo_id,
            repo_type='dataset',
            revision=self.revision,
            allow_patterns=[self.splits[self.split]],
            local_dir=self.root,
        )

    def plot(
        self,
        sample: dict[str, Tensor],
        show_titles: bool = True,
        suptitle: str | None = None,
    ) -> Figure:
        """Plot a sample from the dataset.

        Args:
            sample: a sample returned by :meth:`__getitem__`
            show_titles: flag indicating whether to show titles above each panel
            suptitle: optional string to use as a suptitle

        Returns:
            a matplotlib Figure with the rendered sample
        """
        def rgb(x: Tensor) -> np.ndarray:
            return percentile_normalization(x[list(self.rgb_bands)].permute(1, 2, 0).numpy())

        panels = [
            ('Cloudy input', rgb(sample['image']), None),
            ('Target', rgb(sample['target']), None),
            ('Cloud opacity', sample['mask'][0].numpy(), 'gray'),
            ('Sentinel-1 VV', sample['sar'][0].numpy(), 'gray'),
            ('Hillshade', sample['dem'][1].numpy(), 'gray'),
        ]
        if 'prediction' in sample:
            panels.insert(1, ('Prediction', rgb(sample['prediction']), None))
        fig, axs = plt.subplots(1, len(panels), figsize=(3 * len(panels), 3))
        for ax, (title, img, cmap) in zip(axs, panels):
            ax.imshow(img, cmap=cmap)
            ax.axis('off')
            if show_titles:
                ax.set_title(title)
        if suptitle is not None:
            plt.suptitle(suptitle)
        return fig
