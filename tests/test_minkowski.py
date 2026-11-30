"""Contrats de l'option Minkowski ajoutée sans retirer les distances historiques."""
from __future__ import annotations

import numpy as np
import pandas as pd

from scripts.compare_minkowski import distance_configs, evaluate_distance
from scripts.train_pipeline import build_model_configs
from src.models import get_searches
from src.preprocessing import FEATURE_COLS


def test_minkowski_is_added_next_to_existing_metrics():
    knn_grid = get_searches()["K-NN"].param_grid["clf__metric"]
    guide_grid = build_model_configs()["KNN"]["params"]["classifier__metric"]

    assert {"euclidean", "manhattan", "minkowski"} <= set(knn_grid)
    assert {"euclidean", "manhattan", "minkowski"} <= set(guide_grid)
    assert get_searches()["K-NN (cosinus)"].estimator.named_steps["clf"].metric == "cosine"


def test_four_distance_configs_are_available():
    configs = dict(distance_configs())
    assert set(configs) == {"euclidean", "manhattan", "minkowski", "cosine"}
    assert configs["manhattan"]["p"] == 1
    assert configs["minkowski"]["p"] == 3


def test_distance_evaluation_is_deterministic_and_readable():
    rng = np.random.default_rng(3)
    n = 40
    frame = pd.DataFrame({
        "Age": rng.integers(20, 65, n),
        "YearsAtCompany": rng.integers(0, 20, n),
        "MonthlyIncome": rng.integers(2000, 10000, n),
        "DistanceFromHome": rng.integers(1, 30, n),
        "TrainingHoursLastYear": rng.integers(0, 40, n),
        "JobLevel": rng.integers(1, 6, n),
        "JobSatisfaction": rng.integers(1, 6, n),
        "WorkLifeBalance": rng.integers(1, 6, n),
        "PerformanceRating": rng.integers(3, 5, n),
        "OverTime": rng.integers(0, 2, n),
        "PromotionLast5Years": rng.integers(0, 2, n),
        "Department": rng.choice(["Sales", "IT", "HR"], n),
    })
    assert list(frame.columns) == FEATURE_COLS
    y = pd.Series(np.arange(n) % 2)

    row = evaluate_distance(frame, y, frame, y, "minkowski", 3)
    second = evaluate_distance(frame, y, frame, y, "minkowski", 3)

    assert row == second
    assert row["metric"] == "minkowski"
    assert row["seuil"] == 0.5
    assert row["random_state"] == 42
    assert np.isfinite(row["AP_test"]) and np.isfinite(row["ROC_AUC_test"])
