#!/usr/bin/env python3

# Copyright (c) TorchGeo Contributors. All rights reserved.
# Licensed under the MIT License.

import io
import os

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

SIZE = 32
N = 4
np.random.seed(0)


def npy(a: np.ndarray) -> bytes:
    b = io.BytesIO()
    np.save(b, a)
    return b.getvalue()


def rows(test: bool) -> dict[str, list[bytes]]:
    if test:
        return {
            'cloudy': [npy(np.random.rand(3, SIZE, SIZE).astype(np.float16)) for _ in range(N)],
            'target': [npy(np.random.rand(3, SIZE, SIZE).astype(np.float16)) for _ in range(N)],
            'cloud_opacity': [npy(np.random.rand(SIZE, SIZE).astype(np.float16)) for _ in range(N)],
            'radar': [npy(np.random.rand(2, SIZE, SIZE).astype(np.float16)) for _ in range(N)],
            'terrain': [npy(np.random.rand(2, SIZE, SIZE).astype(np.float16)) for _ in range(N)],
        }
    dn = lambda: npy(np.random.randint(0, 1024, (3, SIZE, SIZE), dtype=np.uint16))
    return {
        'cloudy': [dn() for _ in range(N)],
        'clear': [dn() for _ in range(N)],
        'alpha': [npy(np.random.rand(SIZE, SIZE).astype(np.float16)) for _ in range(N)],
        'radar': [npy(np.random.rand(2, SIZE // 4, SIZE // 4).astype(np.float16)) for _ in range(N)],
        'terrain': [npy((1.5 * np.random.rand(2, SIZE // 4, SIZE // 4)).astype(np.float16)) for _ in range(N)],
    }


for path, test in (
    ('data/benchmark/test-00000-of-00001.parquet', True),
    ('data/curated/train/train-00000.parquet', False),
    ('data/curated/validation/validation-00000.parquet', False),
    ('data/curated/test_pair/test_pair-00000.parquet', False),
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    pq.write_table(pa.table(rows(test)), path, row_group_size=2)
