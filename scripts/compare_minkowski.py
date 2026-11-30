"""Compare les distances euclidienne, Manhattan, Minkowski et cosinus.

Usage : python scripts/compare_minkowski.py

Deux effets :
1. réajuste la grille K-NN de ``src.models`` (elle contient désormais
   ``minkowski``) et rafraîchit son cache ``models/cache/k_nn_search.joblib`` ;
2. écrit ``results/minkowski_comparison.csv`` avec des métriques de test
   calculées au seuil fixe 0,5, à des fins de comparaison descriptive.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.models import RANDOM_STATE, fit_search, get_searches  # noqa: E402
from src.preprocessing import build_preprocessor  # noqa: E402
from scripts.train_models import load_split  # noqa: E402

RESULTS = ROOT / "results"
THRESHOLD = 0.5
N_NEIGHBORS = 31


def distance_configs() -> list[tuple[str, dict]]:
    """Configurations côte à côte ; les trois options historiques sont conservées."""
    return [
        ("euclidean", {"metric": "euclidean", "p": 2}),
        ("manhattan", {"metric": "manhattan", "p": 1}),
        ("minkowski", {"metric": "minkowski", "p": 3}),
        ("cosine", {"metric": "cosine", "p": 2}),
    ]


def evaluate_distance(X_tr, y_tr, X_te, y_te, metric: str, p: int) -> dict:
    """Ajuste un K-NN unique et évalue la classe Yes sur le jeu de test."""
    classifier = KNeighborsClassifier(
        n_neighbors=N_NEIGHBORS, metric=metric, p=p, weights="distance"
    )
    pipe = Pipeline([("prep", build_preprocessor()), ("clf", classifier)])
    pipe.fit(X_tr, y_tr)
    proba = pipe.predict_proba(X_te)[:, 1]
    return {
        "metric": metric,
        "p": p,
        "n_neighbors": N_NEIGHBORS,
        "AP_test": float(average_precision_score(y_te, proba)),
        "ROC_AUC_test": float(roc_auc_score(y_te, proba)),
        "F1_test_seuil_0_5": float(f1_score(y_te, (proba >= THRESHOLD).astype(int))),
        "seuil": THRESHOLD,
        "random_state": RANDOM_STATE,
    }


def compare_distances(X_tr, y_tr, X_te, y_te) -> pd.DataFrame:
    rows = [
        evaluate_distance(X_tr, y_tr, X_te, y_te, metric, params["p"])
        for metric, params in distance_configs()
    ]
    return pd.DataFrame(rows)


def main() -> None:
    X_tr, X_te, y_tr, y_te = load_split()
    if X_tr.empty:
        raise FileNotFoundError("Données traitées absentes : lancez scripts/run_preprocessing.py")

    print("Rafraîchissement de la grille K-NN (inclut désormais minkowski) …")
    search = fit_search("K-NN", get_searches()["K-NN"], X_tr, y_tr, force=True)
    metrics = sorted({str(p.get("clf__metric")) for p in search.cv_results_["params"]})
    print(f"Métriques présentes dans la grille : {', '.join(metrics)}")

    comparison = compare_distances(X_tr, y_tr, X_te, y_te)
    RESULTS.mkdir(parents=True, exist_ok=True)
    output = RESULTS / "minkowski_comparison.csv"
    comparison.round(6).to_csv(output, index=False)
    print(comparison.round(4).to_string(index=False))
    print(f"Écrit : {output.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
