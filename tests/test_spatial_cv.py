"""Spatial separation guarantees."""
import itertools

import numpy as np
from sklearn.model_selection import GroupKFold

from conftest import synthetic_samples
from src import config, data_checks, train_eval


def test_zero_block_overlap_between_folds():
    df = data_checks.assign_blocks(synthetic_samples(200))
    syr = df[df.basin == config.TRAIN_BASIN].reset_index(drop=True)
    assert syr.block_id.nunique() >= config.N_SPLITS
    seen_val = set()
    for tr, va in GroupKFold(config.N_SPLITS).split(syr, syr.target, syr.block_id):
        tr_b, va_b = set(syr.block_id[tr]), set(syr.block_id[va])
        assert tr_b.isdisjoint(va_b)
        assert seen_val.isdisjoint(va_b)       # each block validated exactly once
        seen_val |= va_b
    assert seen_val == set(syr.block_id)


def test_block_ids_never_shared_across_basins():
    df = data_checks.assign_blocks(synthetic_samples(200))
    by = df.groupby("basin").block_id.apply(set)
    for a, b in itertools.combinations(by.index, 2):
        assert by[a].isdisjoint(by[b])
    assert all(bid.startswith(f"{b}:") for b, bid in zip(df.basin, df.block_id))


def test_block_size_is_005_degrees():
    w, s, _, _ = config.BASINS["syrdarya"]
    import pandas as pd
    pts = pd.DataFrame({"basin": "syrdarya", "longitude": [w + 0.001, w + 0.049, w + 0.051],
                        "latitude": [s + 0.001] * 3})
    ids = data_checks.assign_blocks(pts).block_id.tolist()
    assert ids[0] == ids[1] != ids[2]


def test_basin_boxes_do_not_overlap():
    for (a, A), (b, B) in itertools.combinations(config.BASINS.items(), 2):
        separate = A[2] <= B[0] or B[2] <= A[0] or A[3] <= B[1] or B[3] <= A[1]
        assert separate, f"{a} and {b} overlap"


def test_sampled_coordinates_stay_in_their_basin():
    df = synthetic_samples(100)
    for b, sub in df.groupby("basin"):
        w, s, e, n = config.BASINS[b]
        assert sub.longitude.between(w, e).all() and sub.latitude.between(s, n).all()


def test_block_cv_deterministic():
    df = data_checks.assign_blocks(synthetic_samples(150))
    syr = df[df.basin == config.TRAIN_BASIN].reset_index(drop=True)
    feats = config.feature_columns()
    model = train_eval.make_models("classification", len(feats), fast=True)["XGBoost"]
    a, fa, sa = train_eval.block_cv("classification", model, syr, feats)
    b, fb, sb = train_eval.block_cv("classification", model, syr, feats)
    assert np.array_equal(a.to_numpy(), b.to_numpy()) and fa.equals(fb) and sa == sb
    model = train_eval.make_models("classification", len(feats), fast=True)["RandomForest"]
    assert np.array_equal(train_eval.block_cv("classification", model, syr, feats)[0],
                          train_eval.block_cv("classification", model, syr, feats)[0])


def test_seed_is_42():
    assert config.SEED == 42


def test_points_outside_country_fail_loudly(tmp_paths):
    """A synthetic 'country' covering only part of the Syrdarya box must trigger the check."""
    import json
    import pytest
    from conftest import synthetic_samples
    w, s, e, n = config.BASINS["syrdarya"]
    others = [config.BASINS[b] for b in config.BASINS if b != "syrdarya"]
    polys = [[[[w, s], [(w + e) / 2, s], [(w + e) / 2, n], [w, n], [w, s]]]]          # half the box
    polys += [[[[a, b], [c, b], [c, d], [a, d], [a, b]]] for a, b, c, d in others]   # other boxes fully
    d = tmp_paths.root / "data" / "boundaries"
    d.mkdir(parents=True, exist_ok=True)
    (d / "uzbekistan.geojson").write_text(json.dumps({"type": "FeatureCollection", "features": [
        {"type": "Feature", "properties": {"name": "test"},
         "geometry": {"type": "MultiPolygon", "coordinates": polys}}]}))
    with pytest.raises(data_checks.DataCheckError, match="outside"):
        data_checks.run_checks(synthetic_samples(150), tmp_paths, task="classification", label="border")
