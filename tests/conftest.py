"""Shared helpers for tests. Synthetic data here is ONLY for unit tests."""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

os.environ.setdefault("MPLBACKEND", "Agg")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import config, indices  # noqa: E402


def synthetic_samples(n_per_basin=150, seed=0, task="classification"):
    """Fake sample table with the same columns the EE sampler produces."""
    rng = np.random.default_rng(seed)
    frames = []
    for basin, (w, s, e, n) in config.BASINS.items():
        cols = {"basin": basin, "longitude": rng.uniform(w, e, n_per_basin),
                "latitude": rng.uniform(s, n, n_per_basin)}
        for season in config.SEASONS:
            dn = {b: rng.uniform(200, 5000, n_per_basin) for b in config.OPTICAL_BANDS}
            for k, v in indices.compute_all(dn).items():
                cols[f"{season}_{k}"] = v
        df = pd.DataFrame(cols)
        signal = df["bare_SI1"] + 0.3 * df["bare_NDSI_SWIR"] + rng.normal(0, 0.03, n_per_basin)
        if task == "classification":
            df["target"] = pd.qcut(signal, 3, labels=[1, 2, 3]).astype(int)
        else:
            df["target"] = 2 + 10 * signal
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    out.insert(0, "pid", [f"p{i:05d}" for i in range(len(out))])
    return out


@pytest.fixture
def tmp_paths(tmp_path):
    return config.Paths(root=tmp_path).ensure()
