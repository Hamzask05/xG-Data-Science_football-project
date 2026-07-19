"""Feature unit tests. Expected values are computed by hand:
a failing test means the formula is wrong, not the test."""
import numpy as np
import pandas as pd
import pytest

import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from src.features import (
    distance_to_goal, shot_angle, defenders_in_cone,
    goalkeeper_distance_to_goal, build_features,
)


# ---------- distance ----------

def test_distance_penalty_spot():
    # Penalty spot (108, 40) -> exactly 12.0
    assert distance_to_goal(np.array([108.0]), np.array([40.0]))[0] == pytest.approx(12.0)

def test_distance_corner():
    # Corner flag (120, 0) -> 40.0 (level with the goal line)
    assert distance_to_goal(np.array([120.0]), np.array([0.0]))[0] == pytest.approx(40.0)

def test_distance_vectorized():
    d = distance_to_goal(np.array([108.0, 120.0]), np.array([40.0, 0.0]))
    assert d.shape == (2,)


# ---------- angle ----------

def test_angle_penalty_spot():
    # From (108, 40): vectors (12, -4) and (12, 4) to the posts
    # cos(theta) = (144-16)/160 = 0.8 -> theta = 0.6435 rad (36.87 deg)
    a = shot_angle(np.array([108.0]), np.array([40.0]))[0]
    assert a == pytest.approx(0.6435, abs=1e-3)

def test_angle_shrinks_with_distance():
    near = shot_angle(np.array([110.0]), np.array([40.0]))[0]
    far = shot_angle(np.array([90.0]), np.array([40.0]))[0]
    assert near > far

def test_angle_shrinks_when_wide():
    center = shot_angle(np.array([108.0]), np.array([40.0]))[0]
    wide = shot_angle(np.array([108.0]), np.array([15.0]))[0]
    assert center > wide


# ---------- defenders in cone ----------

def _ff(players):
    return [
        {"location": [px, py], "teammate": tm, "position": {"name": pos}}
        for px, py, tm, pos in players
    ]

def test_cone_counts_defender_in_front():
    ff = _ff([(114, 40, False, "Center Back")])
    assert defenders_in_cone(ff, 108.0, 40.0) == 1

def test_cone_ignores_gk_teammates_and_outside():
    ff = _ff([
        (119, 40, False, "Goalkeeper"),     # keeper: excluded
        (114, 40, True, "Center Forward"),  # teammate: excluded
        (100, 40, False, "Center Back"),    # behind the shooter: outside
        (114, 70, False, "Center Back"),    # far wide: outside
    ])
    assert defenders_in_cone(ff, 108.0, 40.0) == 0

def test_cone_handles_missing():
    assert defenders_in_cone(None, 108.0, 40.0) == 0
    assert defenders_in_cone(float("nan"), 108.0, 40.0) == 0


# ---------- goalkeeper distance ----------

def test_goalkeeper_distance():
    ff = _ff([(118.0, 40.0, False, "Goalkeeper")])
    assert goalkeeper_distance_to_goal(ff) == pytest.approx(2.0)

def test_goalkeeper_missing_is_nan():
    assert np.isnan(goalkeeper_distance_to_goal(None))


# ---------- build_features ----------

def test_build_features_no_leakage_and_required_columns():
    shots = pd.DataFrame({
        "match_id": [1, 1, 2],
        "player": ["A", "B", "C"],
        "x": [108.0, 100.0, 115.0],
        "y": [40.0, 30.0, 44.0],
        "body_part": ["Right Foot", "Head", "Left Foot"],
        "shot_type": ["Open Play", "Open Play", "Free Kick"],
        "under_pressure": [True, False, False],
        "statsbomb_xg": [0.7, 0.05, 0.3],
        "is_goal": [1, 0, 0],
        "freeze_frame": [None, None, None],
    })
    out = build_features(shots)
    for col in ["distance", "angle", "is_goal", "match_id"]:
        assert col in out.columns, f"missing column: {col}"
    # Anti-leakage: the answer must not be among the features
    assert "statsbomb_xg" not in out.columns
    assert "shot_outcome" not in out.columns
    assert len(out) == 3
