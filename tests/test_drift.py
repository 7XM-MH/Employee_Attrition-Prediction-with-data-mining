"""Contrats de la surveillance de dérive : PSI, KS et garde-fous."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.drift import (
    build_drift_report,
    kolmogorov_smirnov,
    population_stability_index,
    probability_yes,
)
from src.preprocessing import FEATURE_COLS, ID_COL, TARGET


class _StubModel:
    classes_ = np.array([0, 1])

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        assert list(X.columns) == FEATURE_COLS
        score = np.clip(X["Age"].to_numpy(dtype=float), 0.0, 1.0)
        return np.column_stack([1.0 - score, score])


def test_psi_is_zero_for_identical_distributions():
    scores = np.linspace(0.01, 0.99, 200)
    assert population_stability_index(scores, scores.copy()) < 1e-9


def test_psi_and_ks_detect_a_shift():
    rng = np.random.default_rng(11)
    reference = rng.beta(2.0, 8.0, 600)
    current = np.clip(reference + 0.30, 0.0, 1.0)

    assert population_stability_index(reference, current) > 0.20
    assert kolmogorov_smirnov(reference, current)["pvalue"] < 0.05


def test_probability_yes_ignores_identifier_and_target():
    frame = pd.DataFrame({col: 0.5 for col in FEATURE_COLS}, index=range(4))
    frame["Age"] = [0.1, 0.2, 0.7, 0.9]
    frame[ID_COL] = ["EMP0001", "EMP0002", "EMP0003", "EMP0004"]
    frame[TARGET] = ["No", "Yes", "Yes", "No"]

    scores = probability_yes(_StubModel(), frame)
    np.testing.assert_allclose(scores, [0.1, 0.2, 0.7, 0.9])

    report = build_drift_report(scores[:2], scores[2:])
    assert report.loc[0, "variable"] == "probability_yes"
    assert report.loc[0, "psi_threshold"] == 0.20
    assert bool(report.loc[0, "alert"]) is True
