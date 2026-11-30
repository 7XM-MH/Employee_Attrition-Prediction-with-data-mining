"""Smoke tests for the app utilities and their ML contracts."""
import pytest
import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


def test_utils_import():
    """Verify that key utility functions can be imported."""
    from app.utils import (
        load_data, load_model, load_bundle, load_json, get_risk_level,
        generate_recommendations,
    )
    assert callable(load_data)
    assert callable(load_bundle)


def test_risk_levels():
    """Verify risk level thresholds return correct labels."""
    from app.utils import get_risk_level
    label, css, emoji = get_risk_level(0.1)
    assert label == "Faible"
    label, css, emoji = get_risk_level(0.45)
    assert label == "Modéré"
    label, css, emoji = get_risk_level(0.8)
    assert label == "Élevé"


def test_recommendations():
    """Verify recommendations are generated for a high-risk profile."""
    from app.utils import generate_recommendations
    row = {
        "OverTime": "Yes",
        "JobSatisfaction": 1,
        "WorkLifeBalance": 1,
        "YearsAtCompany": 1,
        "MonthlyIncome": 3500,
        "DistanceFromHome": 40,
        "PromotionLast5Years": "No",
        "TrainingHoursLastYear": 5,
    }
    recs = generate_recommendations(row, 0.8)
    assert len(recs) >= 3


def test_data_loads():
    """Verify the raw dataset loads correctly if available."""
    from app.utils import load_data
    # This test depends on data file existing
    df = load_data()
    if df is not None:
        assert "Attrition" in df.columns
        assert len(df) == 10000


def test_preprocessing_import():
    """Verify preprocessing constants are importable."""
    from src.preprocessing import NUMERICAL_FEATURES, CATEGORICAL_FEATURES, TARGET
    assert len(NUMERICAL_FEATURES) == 9
    assert len(CATEGORICAL_FEATURES) == 3
    assert TARGET == "Attrition"


def test_feature_contract_alignment():
    """The UI must use the exact 12 model features, in the model's order."""
    from app.utils import ALL_FEATURES, FEATURE_COLS, ID_COL, TARGET
    from src.preprocessing import FEATURE_COLS as SOURCE_FEATURES
    assert FEATURE_COLS == SOURCE_FEATURES
    assert ALL_FEATURES == FEATURE_COLS
    assert len(ALL_FEATURES) == 12
    assert ID_COL == "EmployeeID" and TARGET == "Attrition"
    assert ID_COL not in ALL_FEATURES
    assert TARGET not in ALL_FEATURES


def test_model_names_contract():
    """The six mandatory algorithm keys must remain unchanged."""
    from app.utils import MODEL_NAMES
    assert set(MODEL_NAMES) == {
        "ZeroR", "KNN", "DecisionTree", "RandomForest", "NaiveBayes", "SVM",
    }


def test_bundle_loader_available():
    """The UI exposes a cached bundle loader with the optimized threshold."""
    from app.utils import load_bundle, load_model
    assert callable(load_bundle)
    assert callable(load_model)


def test_explain_local_refuses_target_and_id():
    """No target nor identifier may reach the centralized explainer."""
    from app.utils import ALL_FEATURES
    from src.explainability import explain_local
    record = {name: 0 for name in ALL_FEATURES}
    record["EmployeeID"] = "EMP0001"
    with pytest.raises(ValueError):
        explain_local({}, record)
    record.pop("EmployeeID")
    record["Attrition"] = "Yes"
    with pytest.raises(ValueError):
        explain_local({}, record)


def test_new_ui_pages_exist():
    """The association-rule and drift screens are part of the ten-screen console."""
    pages = Path(__file__).resolve().parent.parent / "app" / "pages"
    assert (pages / "7_Regles_Association.py").is_file()
    assert (pages / "8_Surveillance_Drift.py").is_file()


def test_association_rules_artifact_contract():
    """The versioned rule report exposes the columns consumed by screen 7."""
    import pandas as pd

    path = Path(__file__).resolve().parent.parent / "results" / "association_rules.csv"
    assert path.is_file()
    rules = pd.read_csv(path)
    required = {
        "antecedent", "consequent", "support", "confidence", "lift",
        "antecedent_support", "consequent_support", "transactions",
    }
    assert required.issubset(rules.columns)
    assert not rules.empty


def test_drift_report_artifact_contract():
    """The versioned drift report exposes the columns consumed by screen 8."""
    import pandas as pd

    path = Path(__file__).resolve().parent.parent / "results" / "drift_report.csv"
    assert path.is_file()
    drift = pd.read_csv(path)
    required = {
        "variable", "psi", "psi_threshold", "ks_statistic", "ks_pvalue",
        "alpha", "psi_alert", "ks_alert", "alert",
        "n_reference", "n_current", "reference_mean", "current_mean",
    }
    assert required.issubset(drift.columns)
    assert not drift.empty


@pytest.mark.parametrize(
    "page_name",
    ["7_Regles_Association.py", "8_Surveillance_Drift.py"],
)
def test_new_ui_page_runs_without_exception(page_name):
    """Each new Streamlit screen must execute with the versioned artifacts."""
    streamlit_testing = pytest.importorskip("streamlit.testing.v1")
    page = Path(__file__).resolve().parent.parent / "app" / "pages" / page_name
    app = streamlit_testing.AppTest.from_file(str(page), default_timeout=30)
    app.run(timeout=30)
    assert not app.exception
