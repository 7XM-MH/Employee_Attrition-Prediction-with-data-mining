"""Surveillance de la dérive des probabilités de départ.

Usage : python scripts/monitor_drift.py
Sorties : results/drift_report.csv, reports/figures/44_drift_probabilities.png

Le bundle models/best_model.joblib doit exister (le générer avec
``python scripts/train_pipeline.py``). La référence et la fenêtre courante sont
deux moitiés déterministes du même jeu, sans utiliser la cible.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.drift import build_drift_report, probability_yes  # noqa: E402
from src.models import load_bundle  # noqa: E402
from src.preprocessing import FEATURE_COLS, load_raw  # noqa: E402

DATA = ROOT / "data" / "raw" / "Employee_Attrition_DataSet.csv"
BUNDLE = ROOT / "models" / "best_model.joblib"
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"
RANDOM_STATE = 42


def plot_distributions(reference: np.ndarray, current: np.ndarray, path: Path) -> Path:
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.hist(reference, bins=25, alpha=0.65, label="référence", color="#22D3EE")
    ax.hist(current, bins=25, alpha=0.65, label="courant", color="#F43F5E")
    ax.axvline(reference.mean(), color="#22D3EE", linestyle="--", linewidth=1.2)
    ax.axvline(current.mean(), color="#F43F5E", linestyle="--", linewidth=1.2)
    ax.set_xlabel("Probabilité de Yes")
    ax.set_ylabel("Effectif")
    ax.set_title("Distribution des scores — surveillance de dérive")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    if not BUNDLE.exists():
        raise FileNotFoundError(f"Bundle introuvable : {BUNDLE}. Lancez scripts/train_pipeline.py")

    bundle = load_bundle(BUNDLE)
    model = bundle["model"]
    raw = load_raw(DATA)
    X = raw.loc[:, FEATURE_COLS].copy()

    X_ref, X_cur = train_test_split(X, test_size=0.20, random_state=RANDOM_STATE)
    ref_scores = probability_yes(model, X_ref)
    cur_scores = probability_yes(model, X_cur)

    report = build_drift_report(ref_scores, cur_scores, psi_threshold=0.20, alpha=0.05)
    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / "drift_report.csv"
    report.to_csv(csv_path, index=False)
    fig_path = plot_distributions(ref_scores, cur_scores, FIGURES / "44_drift_probabilities.png")

    print(report.to_string(index=False))
    print(f"Écrit : {csv_path.relative_to(ROOT)}")
    print(f"Écrit : {fig_path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
