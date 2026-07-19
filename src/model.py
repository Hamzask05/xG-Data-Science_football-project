"""Training, evaluation and calibration of the xG models.

Unit-tested: pytest tests/test_model.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FEATURES_BASELINE = ["distance", "angle"]
TARGET = "is_goal"


def split_by_match(df: pd.DataFrame, test_frac: float = 0.2, seed: int = 42):
    """Train/test split BY MATCH — never by shot.

    Shots from the same match are correlated (same defence, same goalkeeper,
    same intensity): if a match straddles train and test, the model is scored
    on shots it has "half seen", and the metrics come out optimistically
    biased. Splitting at the match level makes the test simulate the real
    task: predicting on a match never seen before.
    """
    match_ids = df["match_id"].unique()

    rng = np.random.default_rng(seed)
    n_test = max(1, int(len(match_ids) * test_frac))
    test_ids = rng.choice(match_ids, size=n_test, replace=False)

    in_test = df["match_id"].isin(test_ids)
    return df[~in_test], df[in_test]


def train_baseline(train: pd.DataFrame):
    """Logistic regression on distance + angle. The reference to beat.

    The scaler matters for two reasons: sklearn's logistic regression is
    L2-regularised by default (penalty is scale-sensitive), and standardised
    features make the coefficients directly comparable.
    """
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[FEATURES_BASELINE], train[TARGET])
    return model


def train_xgboost(train: pd.DataFrame, features: list[str]):
    """XGBoost over the full feature set, tuned with a match-grouped CV.

    scale_pos_weight is deliberately NOT used: it re-weights the rare class
    to improve ranking, but it inflates every probability (mean prediction
    drifts far above the base rate). An xG IS a probability — we optimise
    log-loss on the data as-is and keep the probabilities honest.
    """
    from sklearn.model_selection import GridSearchCV, GroupKFold
    from xgboost import XGBClassifier

    xgb = XGBClassifier(
        objective="binary:logistic",
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )

    grid = GridSearchCV(
        xgb,
        param_grid={
            "max_depth": [3, 4, 6],
            "n_estimators": [100, 300],
            "learning_rate": [0.05, 0.1],
        },
        scoring="neg_log_loss",
        cv=GroupKFold(n_splits=5),  # hyperparameters selected on match-grouped folds
    )
    grid.fit(train[features], train[TARGET], groups=train["match_id"])

    print("best hyperparameters:", grid.best_params_)
    print(f"CV log-loss: {-grid.best_score_:.4f}")
    return grid.best_estimator_


def evaluate(model, test: pd.DataFrame, features: list[str]) -> dict:
    """Probability-quality metrics (accuracy is meaningless at a ~11% base rate)."""
    from sklearn.metrics import brier_score_loss, log_loss
    proba = model.predict_proba(test[features])[:, 1]
    return {
        "log_loss": log_loss(test[TARGET], proba),
        "brier": brier_score_loss(test[TARGET], proba),
        "mean_pred": float(proba.mean()),
        "base_rate": float(test[TARGET].mean()),
    }


def calibration_table(y_true: np.ndarray, proba: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    """Reliability table: mean predicted probability vs observed goal rate per bin.

    A calibrated model has mean_predicted ≈ observed_rate in every bin —
    i.e. "when it says 20%, it happens 20% of the time".
    """
    y_true = np.asarray(y_true)
    proba = np.asarray(proba)

    bins = np.clip((proba * n_bins).astype(int), 0, n_bins - 1)
    table = (pd.DataFrame({"bin": bins, "proba": proba, "goal": y_true})
             .groupby("bin")
             .agg(mean_predicted=("proba", "mean"),
                  observed_rate=("goal", "mean"),
                  count=("goal", "size")))
    return table
