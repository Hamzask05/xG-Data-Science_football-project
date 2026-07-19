"""Feature engineering for the xG model.

Every function is unit-tested against hand-computed values:
pytest tests/test_features.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# StatsBomb pitch geometry
GOAL_X = 120.0
GOAL_Y_CENTER = 40.0
POST_LEFT_Y = 36.0
POST_RIGHT_Y = 44.0


def distance_to_goal(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Euclidean distance from the shot to the goal centre (120, 40)."""
    return np.sqrt((GOAL_X - x) ** 2 + (GOAL_Y_CENTER - y) ** 2)


def shot_angle(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Angle (radians) under which the shooter "sees" the goal mouth.

    Angle between the two vectors going from the shot location to each post.
    A wide angle means a lot of visible target; it shrinks with distance and
    with how far wide of the goal the shot is taken — which is why this single
    feature carries most of the predictive signal of any xG model.
    """
    ux = GOAL_X - x
    uy = POST_LEFT_Y - y
    vx = GOAL_X - x
    vy = POST_RIGHT_Y - y

    u_dot_v = ux * vx + uy * vy
    norm_u = np.sqrt(ux ** 2 + uy ** 2)
    norm_v = np.sqrt(vx ** 2 + vy ** 2)

    cos_theta = np.clip(u_dot_v / (norm_u * norm_v), -1.0, 1.0)
    return np.arccos(cos_theta)


def _side(ax: float, ay: float, bx: float, by: float, px: float, py: float) -> float:
    """2D cross product sign: which side of segment AB the point P lies on."""
    return (bx - ax) * (py - ay) - (by - ay) * (px - ax)


def defenders_in_cone(freeze_frame: object, x: float, y: float) -> int:
    """Number of OPPOSING outfield players inside the shot-to-posts triangle.

    Uses the "same side" test: P is inside triangle (shot, post1, post2) iff
    the three cross products (one per edge) all share the same sign.
    Missing/empty freeze frames return 0.
    """
    if not isinstance(freeze_frame, (list, tuple)) or len(freeze_frame) == 0:
        return 0

    count = 0
    for player in freeze_frame:
        if player.get("teammate"):
            continue
        position = (player.get("position") or {}).get("name")
        if position == "Goalkeeper":
            continue
        loc = player.get("location")
        if not loc:
            continue
        px, py = float(loc[0]), float(loc[1])

        d1 = _side(x, y, GOAL_X, POST_LEFT_Y, px, py)
        d2 = _side(GOAL_X, POST_LEFT_Y, GOAL_X, POST_RIGHT_Y, px, py)
        d3 = _side(GOAL_X, POST_RIGHT_Y, x, y, px, py)

        has_neg = (d1 < 0) or (d2 < 0) or (d3 < 0)
        has_pos = (d1 > 0) or (d2 > 0) or (d3 > 0)
        if not (has_neg and has_pos):  # all same sign (or on an edge) -> inside
            count += 1
    return count


def goalkeeper_distance_to_goal(freeze_frame: object) -> float:
    """Depth of the OPPOSING goalkeeper off his line (nan when unknown)."""
    if not isinstance(freeze_frame, (list, tuple)):
        return float("nan")
    for player in freeze_frame:
        if player.get("teammate"):
            continue
        if (player.get("position") or {}).get("name") == "Goalkeeper":
            loc = player.get("location")
            if loc:
                return float(GOAL_X - loc[0])
    return float("nan")


def build_features(shots: pd.DataFrame) -> pd.DataFrame:
    """Assemble the final feature table from extract_shots() output.

    Output contains ONLY features + target + match_id: the label-adjacent
    columns (shot_outcome, statsbomb_xg) are never copied over, which makes
    target leakage structurally impossible downstream.
    """
    out = pd.DataFrame(index=shots.index)

    x = shots["x"].to_numpy()
    y = shots["y"].to_numpy()
    out["distance"] = distance_to_goal(x, y)
    out["angle"] = shot_angle(x, y)

    out["n_defenders_cone"] = shots.apply(
        lambda r: defenders_in_cone(r["freeze_frame"], r["x"], r["y"]), axis=1)
    out["gk_distance"] = shots["freeze_frame"].apply(goalkeeper_distance_to_goal)

    out["is_head"] = (shots["body_part"] == "Head").astype(int)
    out["is_foot"] = shots["body_part"].isin(["Right Foot", "Left Foot"]).astype(int)
    out["under_pressure"] = shots["under_pressure"].astype(int)
    out["open_play"] = (shots["shot_type"] == "Open Play").astype(int)

    out["is_goal"] = shots["is_goal"].to_numpy()
    out["match_id"] = shots["match_id"].to_numpy()  # for grouped splits, never a feature
    return out
