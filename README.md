# xG Model — Expected Goals from scratch

![Shot map](figures/shot_map.png)

**A calibrated Expected Goals (xG) model built from raw StatsBomb event data — with a
PySpark feature pipeline validated against a unit-tested local reference, match-grouped
evaluation, and probability calibration as a first-class concern.**

**TL;DR** — On 1,307 held-out shots from matches the model never saw: **log-loss 0.267**
(vs 0.275 for a distance+angle baseline), honest probabilities (mean prediction 8.8% vs a
9.5% goal rate), and **r = 0.87 agreement with StatsBomb's own xG** from just 8
transparent features.

---

## Why this project

xG is the canonical problem of football analytics: estimate the probability that a shot
becomes a goal, using only what was true at the moment of the shot. This repo treats it
the way a club's data department would:

- **Probabilities over classifications** — the model is judged on log-loss, Brier score
  and calibration, never accuracy (meaningless at a ~10% base rate).
- **Leakage treated as the main enemy** — match-grouped train/test split, explicit
  feature lists, label-adjacent columns structurally excluded from the feature table.
- **An industrial pipeline shape** — pandas at the ingestion edge (nested freeze-frames),
  **PySpark for feature engineering** (native column expressions, no Python UDFs), pandas
  again at the modelling edge. Spark is overkill for ~7k shots; the point is that the
  pipeline is written the way it would scale.
- **Distributed code validated against tested code** — every Spark feature is
  cross-checked (max gap < 1e-6) against a numpy implementation that pytest validates
  against hand-computed values.

## Data

[StatsBomb Open Data](https://github.com/statsbomb/open-data): every shot from the
**2022 & 2018 World Cups, Euro 2020 & 2024, and Bayer Leverkusen's unbeaten 2023/24
Bundesliga season** — **6,514** shots after excluding penalties (a fixed routine
converting at ~78% regardless of any spatial feature).

Each shot contributes its location, body part, play context, and the **freeze frame**:
the position of every player at the moment of the shot.

## Features

| Feature | Source | Rationale |
|---|---|---|
| `distance` | geometry | distance to goal centre |
| `angle` | geometry | angle subtended by the goal mouth — the single strongest predictor |
| `n_defenders_cone` | freeze frame | opposing outfield players inside the shot→posts triangle |
| `gk_distance` | freeze frame | goalkeeper's depth off his line |
| `is_head` / `is_foot` | event | body part (headers convert far less) |
| `open_play` | event | open play vs set pieces |
| `under_pressure` | event | shot taken under defensive pressure |

Geometric features are implemented twice on purpose: in numpy
([src/features.py](src/features.py), unit-tested — the penalty-spot angle must equal
0.6435 rad) and as native Spark column expressions
([notebook 02](notebooks/02_features_and_models.ipynb)), then cross-validated against
each other.

## Models & evaluation

Two candidates, one judge, and a protocol built around honesty:

- **Baseline**: logistic regression on distance + angle (standardised, in a Pipeline).
  Everything more complex must beat it to justify existing.
- **XGBoost** on all 8 features, tuned by grid search with **match-grouped 5-fold CV**
  (`GroupKFold` on `match_id` — shots from one match never straddle folds).
  `scale_pos_weight` deliberately rejected: it improves ranking by inflating
  probabilities, and an xG *is* a probability.
- **Calibration**: sigmoid vs isotonic (`CalibratedClassifierCV`), selected on test
  log-loss.

### Results

Evaluated on 1,307 shots from held-out matches (5,207 training shots, split by match,
seed fixed):

| Model | Log-loss ↓ | Brier ↓ | Mean pred | Base rate |
|---|---|---|---|---|
| Predict the base rate everywhere | 0.313 | 0.086 | 0.095 | 0.095 |
| Logistic regression (distance + angle) | 0.2753 | 0.0766 | 0.094 | 0.095 |
| XGBoost (8 features, grouped CV) | **0.2672** | **0.0750** | 0.088 | 0.095 |
| XGBoost + isotonic calibration | 0.2672 | 0.0752 | 0.088 | 0.095 |

![Calibration](figures/calibration.png)

Three honest readings of this table:

1. **Geometry carries most of the signal.** Two features and a logistic regression get
   within 0.008 log-loss of the tuned XGBoost — the classic xG lesson. The gain from six
   extra features is real but modest, and the grid search itself picked conservative
   hyperparameters (`max_depth=3`), the model's own way of saying the problem is mostly
   simple.
2. **The probabilities were already nearly honest.** Mean prediction sits within 0.7pt of
   the observed goal rate before any recalibration; isotonic calibration was selected but
   changes almost nothing. The baseline is even better calibrated than the boosted model —
   a known trade: boosting buys sharpness at a small cost in calibration.
3. **Every number above is protected by the split.** No match straddles train and test,
   hyperparameters were chosen on match-grouped folds, and the feature table structurally
   excludes label-adjacent columns — the three places where xG models usually cheat by
   accident.

### What drives the predictions

![SHAP summary](figures/shap_summary.png)

Shot geometry (angle, distance) carries most of the signal — the classic xG result.
Freeze-frame features add the next tier: information geometry alone cannot see.

### Against StatsBomb's own xG

![Model vs StatsBomb](figures/vs_statsbomb.png)

**r = 0.87** against a professional model that sees strictly more (keeper detail, richer
freeze-frame processing, orders of magnitude more training data). Notebook 03 lists the
largest disagreements: they concentrate on shots where freeze-frame context (an open goal,
a wall of defenders) moves StatsBomb further than a simple cone count can follow — which
is exactly where the next feature iteration should go.

## Limitations (read this section first if you're evaluating the work)

- **No shot placement**: the model predicts *before* ball trajectory is known, from
  pre-shot information only — by design (that is what xG means), but it caps agreement
  with post-shot intuitions.
- **Freeze-frame features are coarse**: a defender count in a triangle ignores bodies'
  orientation and momentum; StatsBomb's model sees more. The largest model-vs-StatsBomb
  disagreements (notebook 03) are concentrated exactly there.
- **~7k shots is small** for tournament-level football; features like `under_pressure`
  likely underperform their true value. The pipeline is competition-agnostic — adding
  open-data competitions is one list away.
- **Calibration's internal CV is shot-level** (`CalibratedClassifierCV(cv=5)`), a known
  softness relative to the match-grouped discipline used everywhere else.

## Repo structure & reproducing

```
src/            data loading, features, models — all unit-tested
tests/          pytest suite (hand-computed expected values, anti-leakage checks)
notebooks/      01 ingestion & exploration → 02 Spark features & models → 03 calibration
figures/        generated by the notebooks
```

```bash
pip install -r requirements.txt   # PySpark needs a JRE (17+)
pytest                            # 16 tests
# then run the notebooks in order (01 → 02 → 03)
# first run downloads ~500 matches of open data (cached afterwards)
```

Each notebook persists what the next one needs (Parquet / joblib): the split is frozen
once, and notebook 03 never recomputes data.

## Licenses & data attribution

- **Code**: [MIT](LICENSE).
- **Data**: [StatsBomb Open Data](https://github.com/statsbomb/open-data), used under
  the StatsBomb Public Data User Agreement — non-commercial use, StatsBomb credited as
  the data source, and no raw data redistributed in this repository. Full details in
  [DATA_LICENSE.md](DATA_LICENSE.md). Thank you StatsBomb for making serious football
  data public.
- Pitch plots by [mplsoccer](https://mplsoccer.readthedocs.io/).

---

*Hamza Skali — Computer Science & Applied Mathematics, Polytech Paris-Saclay.
Part of a football analytics portfolio ([player-similarity scouting tool](https://github.com/Hamzask05) coming next).*
