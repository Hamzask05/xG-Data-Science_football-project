"""StatsBomb Open Data loading utilities.

StatsBomb pitch reference:
- Pitch is 120 x 80. The attacked goal sits at x=120, posts at y=36 and y=44.
- A shot is an event with type == "Shot"; its position is `location` = [x, y].
- `shot_freeze_frame` is the snapshot of every player's position at the moment
  of the shot (list of dicts with location / teammate / position).
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd
from statsbombpy import sb

CACHE_DIR = Path(__file__).resolve().parents[1] / "data_cache"

# Open-data competitions used to train the model: (competition_id, season_id)
DEFAULT_COMPETITIONS = [
    (43, 106),   # FIFA World Cup 2022
    (43, 3),     # FIFA World Cup 2018
    (55, 43),    # UEFA Euro 2020
    (55, 282),   # UEFA Euro 2024
    (9, 281),    # Bundesliga 2023/24
]


def list_competitions() -> pd.DataFrame:
    """All competitions available in StatsBomb open data."""
    return sb.competitions()


def extract_shots(events: pd.DataFrame) -> pd.DataFrame:
    """Filter shots and flatten location/outcome into simple columns.

    Guaranteed output columns: match_id, player, x, y, body_part, shot_type,
    under_pressure, statsbomb_xg, is_goal, freeze_frame.
    """
    shots = events[events["type"] == "Shot"].copy()
    shots[["x", "y"]] = pd.DataFrame(shots["location"].tolist(), index=shots.index)
    shots["body_part"] = shots["shot_body_part"]
    shots["under_pressure"] = shots["under_pressure"].eq(True)  # NaN -> False
    shots["statsbomb_xg"] = shots["shot_statsbomb_xg"]
    shots["is_goal"] = (shots["shot_outcome"] == "Goal").astype(int)
    shots["freeze_frame"] = shots.get("shot_freeze_frame")
    keep = ["match_id", "player", "x", "y", "body_part", "shot_type",
            "under_pressure", "statsbomb_xg", "is_goal", "freeze_frame"]
    return shots[keep].reset_index(drop=True)


def load_shots(competitions: list[tuple[int, int]] = DEFAULT_COMPETITIONS,
               cache_dir: Path = CACHE_DIR) -> pd.DataFrame:
    """Shots for all requested competitions, with a per-competition disk cache.

    statsbombpy does not cache to disk (~1 HTTP request per match), so each
    competition is downloaded once (with a progress counter) and then re-read
    instantly from data_cache/.
    """
    cache_dir.mkdir(exist_ok=True)
    frames = []
    for comp_id, season_id in competitions:
        cache_file = cache_dir / f"shots_{comp_id}_{season_id}.pkl"
        if cache_file.exists():
            frames.append(pd.read_pickle(cache_file))
            continue
        matches = sb.matches(competition_id=comp_id, season_id=season_id)
        match_ids = list(matches["match_id"])
        comp_shots = []
        for i, match_id in enumerate(match_ids, 1):
            print(f"\rDownloading ({comp_id},{season_id}): match {i}/{len(match_ids)}",
                  end="", flush=True)
            ev = sb.events(match_id=match_id)
            ev["match_id"] = match_id
            comp_shots.append(extract_shots(ev))
        print(" done")
        df = pd.concat(comp_shots, ignore_index=True)
        df.to_pickle(cache_file)  # pickle: nested freeze_frame doesn't fit parquet
        frames.append(df)
    return pd.concat(frames, ignore_index=True)
