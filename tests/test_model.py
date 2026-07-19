"""Split and calibration unit tests."""
import numpy as np
import pandas as pd
import pytest

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.model import split_by_match, calibration_table


def _fake_shots(n_matches=20, shots_per_match=15, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        for _ in range(shots_per_match):
            rows.append({"match_id": m, "distance": rng.uniform(5, 40),
                         "angle": rng.uniform(0.1, 1.0),
                         "is_goal": int(rng.random() < 0.1)})
    return pd.DataFrame(rows)


def test_split_no_match_overlap():
    df = _fake_shots()
    train, test = split_by_match(df, test_frac=0.2, seed=1)
    overlap = set(train["match_id"]) & set(test["match_id"])
    assert overlap == set(), f"matches on both sides: {overlap} -> leakage"

def test_split_sizes_reasonable():
    df = _fake_shots()
    train, test = split_by_match(df, test_frac=0.2, seed=1)
    assert len(train) + len(test) == len(df)
    assert 0.05 < len(test) / len(df) < 0.4

def test_split_reproducible():
    df = _fake_shots()
    _, t1 = split_by_match(df, test_frac=0.2, seed=7)
    _, t2 = split_by_match(df, test_frac=0.2, seed=7)
    assert sorted(t1["match_id"].unique()) == sorted(t2["match_id"].unique())


def test_calibration_perfect_model():
    # A perfectly calibrated "model": outcomes generated from the probabilities
    rng = np.random.default_rng(3)
    proba = rng.uniform(0.01, 0.99, size=20000)
    y = (rng.random(20000) < proba).astype(int)
    tab = calibration_table(y, proba, n_bins=10)
    assert len(tab) == 10
    num = tab.select_dtypes("number")
    pred_col, obs_col = num.columns[0], num.columns[1]
    assert np.allclose(num[pred_col], num[obs_col], atol=0.03), (
        "for a perfectly calibrated model, mean predicted ≈ observed rate in every bin"
    )
