"""Shared motion fixtures for dataset-independent quality and support checks."""

import numpy as np
from omegaconf import OmegaConf
import pytest

from h2r_bench.preprocess.config import compose_config

VERSION = "v0.4"  # Tests name one suite version explicitly.


@pytest.fixture
def processing_config():
    return OmegaConf.to_container(compose_config(VERSION, [
        '+oakink2/sequences@_global_=source']), resolve=True)


@pytest.fixture
def source_motion():
    def make(n=61):
        q = np.tile([1., 0, 0, 0], (n, 1, 1))
        data = {'source_frame': np.arange(100, 100+n), 'source_time_s': np.arange(100, 100+n)/120,
                'part_pos_m': np.zeros((n, 1, 3)), 'part_quat_wxyz': q.copy()}
        for side in ('left', 'right'):
            data[f'{side}_mano_trans'] = np.zeros((n, 3))
            data[f'{side}_mano_quat'] = np.repeat(q, 16, axis=1)
            data[f'{side}_mano_shape'] = np.zeros(10)
        return data

    return make
