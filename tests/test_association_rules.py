"""Contrats des règles d'association : périmètre, métriques, déterminisme."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.association_rules import discretize_features, mine_rules
from src.preprocessing import FEATURE_COLS, ID_COL, TARGET


def _frame() -> pd.DataFrame:
    rng = np.random.default_rng(7)
    n = 12
    return pd.DataFrame({
        "Age": np.linspace(22, 60, n),
        "YearsAtCompany": np.arange(n, dtype=float),
        "MonthlyIncome": rng.integers(3000, 12000, n).astype(float),
        "DistanceFromHome": np.arange(1, n + 1, dtype=float),
        "TrainingHoursLastYear": np.arange(2, n + 2, dtype=float),
        "JobLevel": np.arange(1, 5).repeat(3)[:n],
        "JobSatisfaction": np.arange(1, 6).repeat(3)[:n],
        "WorkLifeBalance": np.arange(1, 5).repeat(3)[:n],
        "PerformanceRating": np.array([3, 4] * (n // 2)),
        "OverTime": np.array([0, 1] * (n // 2)),
        "PromotionLast5Years": np.array([1, 0, 0] * (n // 3 + 1))[:n],
        "Department": (["Sales", "IT", "HR", "Finance"] * (n // 4 + 1))[:n],
        ID_COL: [f"EMP{i:04d}" for i in range(n)],
        TARGET: ["No", "Yes"] * (n // 2),
    })


def test_discretization_uses_only_business_features():
    frame = _frame()
    items = discretize_features(frame, q=4)

    assert list(items.columns) == FEATURE_COLS
    flat = pd.unique(items.to_numpy().ravel()).tolist()
    assert not any("EMP" in item for item in flat)
    assert not any("Yes" in item or "No" in item for item in flat)
    assert all("=" in item for item in flat)


def test_mined_rules_metrics_are_consistent():
    rules = mine_rules(_frame(), min_support=0.10, min_confidence=0.10, q=4)

    assert not rules.empty
    assert (rules["support"] >= 0.10).all()
    assert (rules["confidence"] >= 0.10).all()
    np.testing.assert_allclose(
        rules["confidence"], rules["support"] / rules["antecedent_support"], rtol=1e-9
    )
    np.testing.assert_allclose(
        rules["lift"], rules["confidence"] / rules["consequent_support"], rtol=1e-9
    )


def test_mining_is_deterministic_and_ignores_id_and_target():
    frame = _frame()
    first = mine_rules(frame, min_support=0.10, min_confidence=0.10, q=4)
    second = mine_rules(frame.sample(frac=1, random_state=1), min_support=0.10,
                        min_confidence=0.10, q=4)

    pd.testing.assert_frame_equal(first, second)
    tokens = " ".join(first["antecedent"].tolist() + first["consequent"].tolist())
    assert "EMP0000" not in tokens
    assert "Attrition=" not in tokens
