"""Audit sampled data before any model sees it.

Fails loudly (``DataCheckError``) on degenerate data. Rows that are dropped
(NaN/Inf features, duplicates, reflectance outside [0, 1], points outside their
basin box) are counted and logged as explicit fallbacks.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from . import config
from .config import Paths


class DataCheckError(RuntimeError):
    pass


def assign_blocks(df: pd.DataFrame, size: float = config.BLOCK_SIZE_DEG) -> pd.DataFrame:
    """Add ``block_id``: a ~5 km grid cell anchored at each basin's SW corner.

    The basin name is part of the id, so blocks can never be shared across basins.
    """
    df = df.copy()
    ids = []
    for basin, lon, lat in zip(df["basin"], df["longitude"], df["latitude"]):
        w, s, _, _ = config.BASINS[basin]
        ix = int(np.floor((lon - w) / size + 1e-9))
        iy = int(np.floor((lat - s) / size + 1e-9))
        ids.append(f"{basin}:{ix:03d}_{iy:03d}")
    df["block_id"] = ids
    return df


def reflectance_columns(cols) -> list[str]:
    return [c for c in cols if c.split("_", 1)[-1] in config.RAW_FEATURE_BANDS]


def run_checks(df: pd.DataFrame, paths: Paths, task: str | None = None,
               label: str = "samples", min_blocks: int = config.N_SPLITS) -> tuple[pd.DataFrame, dict]:
    paths.ensure()
    feats = [c for c in config.feature_columns() if c in df.columns]
    missing = sorted(set(config.feature_columns()) - set(feats))
    required = {"basin", "longitude", "latitude", "target"}
    if missing or not required <= set(df.columns):
        raise DataCheckError(f"Missing columns: features={missing} "
                             f"required={sorted(required - set(df.columns))}")
    rep: dict = {"label": label, "n_input": int(len(df))}

    # --- NaN / Inf -------------------------------------------------------
    num = df[feats + ["target", "longitude", "latitude"]].apply(pd.to_numeric, errors="coerce")
    nan_counts = num.isna().sum()
    inf_counts = np.isinf(num.to_numpy(dtype="float64")).sum(axis=0)
    rep["nan_per_column"] = {k: int(v) for k, v in nan_counts.items() if v}
    rep["inf_per_column"] = {c: int(v) for c, v in zip(num.columns, inf_counts) if v}
    bad = num.isna().any(axis=1) | np.isinf(num.to_numpy(dtype="float64")).any(axis=1)
    df = df.loc[~bad].copy()
    df[feats + ["target", "longitude", "latitude"]] = num.loc[~bad]
    rep["dropped_nan_inf"] = int(bad.sum())

    # --- reflectance range ----------------------------------------------
    rcols = reflectance_columns(feats)
    out_rng = ((df[rcols] < 0) | (df[rcols] > 1))
    rep["reflectance_out_of_range_per_column"] = {c: int(v) for c, v in out_rng.sum().items() if v}
    rmask = out_rng.any(axis=1)
    rep["dropped_reflectance_out_of_range"] = int(rmask.sum())
    df = df.loc[~rmask]

    # --- duplicates (same basin + coordinates) ---------------------------
    dup = df.duplicated(subset=["basin", "longitude", "latitude"])
    rep["dropped_duplicates"] = int(dup.sum())
    df = df.loc[~dup]

    # --- bounds -----------------------------------------------------------
    inside = np.ones(len(df), bool)
    bounds = {}
    for basin, sub in df.groupby("basin"):
        if basin not in config.BASINS:
            raise DataCheckError(f"Unknown basin {basin!r}")
        w, s, e, n = config.BASINS[basin]
        ok = sub.longitude.between(w, e) & sub.latitude.between(s, n)
        inside[df.index.get_indexer(sub.index[~ok])] = False
        bounds[basin] = {"lon_min": float(sub.longitude.min()), "lon_max": float(sub.longitude.max()),
                         "lat_min": float(sub.latitude.min()), "lat_max": float(sub.latitude.max()),
                         "box": [w, s, e, n]}
    rep["bounds"] = bounds
    rep["dropped_outside_box"] = int((~inside).sum())
    df = df.loc[inside]

    for k in ("dropped_nan_inf", "dropped_reflectance_out_of_range", "dropped_duplicates",
              "dropped_outside_box"):
        if rep[k]:
            config.log_fallback(paths, "data_checks", f"{label}: {k} = {rep[k]} rows removed")

    # --- inside the country? (audit with the display boundary, 1 km tolerance)
    from . import boundaries
    country = boundaries.load(paths)[0] if config.CLIP_TO_COUNTRY else None
    if country:
        from shapely.geometry import Point, shape
        from shapely.prepared import prep
        uz = prep(shape(country["features"][0]["geometry"]).buffer(0.01))
        out_c = np.array([not uz.contains(Point(x, y)) for x, y in zip(df.longitude, df.latitude)])
        rep["outside_country"] = {b: int(out_c[(df.basin == b).to_numpy()].sum()) for b in df.basin.unique()}
        if out_c.mean() > 0.01:
            raise DataCheckError(f"{out_c.sum()} points ({out_c.mean():.1%}) lie outside "
                                 f"{config.COUNTRY_NAME}: {rep['outside_country']}. Re-sample with "
                                 "CLIP_TO_COUNTRY = True.")
        if out_c.any():
            config.log_fallback(paths, "data_checks", f"{label}: {int(out_c.sum())} points within 1 km of "
                                "the border fall outside the simplified display boundary; removed")
            df = df.loc[~out_c]

    # --- blocks -----------------------------------------------------------
    df = assign_blocks(df)
    blocks = df.groupby("basin")["block_id"].apply(lambda s: set(s))
    overlap = {f"{a}&{b}": len(blocks[a] & blocks[b])
               for i, a in enumerate(blocks.index) for b in blocks.index[i + 1:]}
    rep["blocks_per_basin"] = {b: len(v) for b, v in blocks.items()}
    rep["cross_basin_block_overlap"] = overlap
    if any(overlap.values()):
        raise DataCheckError(f"block_id shared across basins: {overlap}")
    nb = rep["blocks_per_basin"].get(config.TRAIN_BASIN, 0)
    if nb < min_blocks:
        raise DataCheckError(f"{config.TRAIN_BASIN} has only {nb} spatial blocks; "
                             f"block CV needs >= {min_blocks}")

    # --- targets / classes -------------------------------------------------
    rep["n_points_per_basin"] = {k: int(v) for k, v in df.basin.value_counts().items()}
    if task == "classification":
        df["target"] = df["target"].round().astype(int)
        cc = df.groupby("basin")["target"].value_counts().unstack(fill_value=0)
        rep["class_counts"] = {b: {str(k): int(v) for k, v in row.items()} for b, row in cc.iterrows()}
        for basin in (config.TRAIN_BASIN,) + tuple(b for _, b in config.TRANSFER_PAIRS):
            present = (cc.loc[basin] > 0).sum() if basin in cc.index else 0
            if present < 2 and basin != config.CONTROL_BASIN:
                raise DataCheckError(
                    f"Degenerate labels: {basin} has {present} class(es) {rep['class_counts'].get(basin)}. "
                    "Classification is impossible; see DATASET_AUDIT.md coverage.")
        tr = cc.loc[config.TRAIN_BASIN]
        rep["imbalance_ratio_train"] = float(tr[tr > 0].max() / tr[tr > 0].min())
    else:
        st = df.groupby("basin")["target"].describe()
        rep["target_stats"] = json.loads(st.to_json(orient="index"))
        if df.loc[df.basin == config.TRAIN_BASIN, "target"].nunique() < 2:
            raise DataCheckError("Degenerate target: constant in the training basin")
    rep["n_output"] = int(len(df))

    out = paths.processed / f"data_check_report_{label}.json"
    out.write_text(json.dumps(rep, indent=2))
    print(f"[checks] {label}: {rep['n_input']} -> {rep['n_output']} rows; blocks "
          f"{rep['blocks_per_basin']}; report -> {out}")
    return df.reset_index(drop=True), rep
