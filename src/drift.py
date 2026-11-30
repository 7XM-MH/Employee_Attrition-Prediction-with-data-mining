"""Surveillance de dérive sur la distribution des probabilités de départ.

Deux contrôles complémentaires sont calculés sur des scores ``predict_proba`` :
le Population Stability Index (PSI, seuil d'alerte 0,2) et le test de
Kolmogorov-Smirnov à deux échantillons (seuil p < 0,05). Le module ne lit ni
``EmployeeID`` ni ``Attrition`` : il ne compare que des distributions de
probabilités produites par le pipeline en service.
"""
from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from .preprocessing import FEATURE_COLS, ID_COL, TARGET

PSI_THRESHOLD = 0.20
KS_ALPHA = 0.05


def _scores(values: Any) -> np.ndarray:
    array = np.asarray(values, dtype=float).ravel()
    array = array[np.isfinite(array)]
    if array.size < 2:
        raise ValueError("Il faut au moins deux probabilités finies par échantillon")
    if np.any((array < 0.0) | (array > 1.0)):
        raise ValueError("Les probabilités doivent appartenir à [0, 1]")
    return array


def population_stability_index(reference: Any, current: Any, bins: int = 10) -> float:
    """PSI déterministe : les tranches sont apprises sur l'échantillon de référence."""
    if bins < 2:
        raise ValueError("bins doit être au moins égal à 2")
    ref = _scores(reference)
    cur = _scores(current)
    quantiles = np.linspace(0.0, 1.0, bins + 1)[1:-1]
    cuts = np.unique(np.quantile(ref, quantiles))
    edges = np.concatenate(([-np.inf], cuts, [np.inf]))
    n_bins = len(edges) - 1

    ref_count, _ = np.histogram(ref, bins=edges)
    cur_count, _ = np.histogram(cur, bins=edges)
    epsilon = 1e-6
    ref_share = (ref_count + epsilon) / (ref_count.sum() + epsilon * n_bins)
    cur_share = (cur_count + epsilon) / (cur_count.sum() + epsilon * n_bins)
    return float(np.sum((cur_share - ref_share) * np.log(cur_share / ref_share)))


def kolmogorov_smirnov(reference: Any, current: Any) -> dict:
    """Statistique KS et p-value du test à deux échantillons."""
    result = ks_2samp(_scores(reference), _scores(current))
    return {"statistic": float(result.statistic), "pvalue": float(result.pvalue)}


def probability_yes(model: Any, frame: pd.DataFrame) -> np.ndarray:
    """Probabilité de la classe ``Yes``, sans jamais utiliser la cible en entrée."""
    X = frame.drop(columns=[c for c in (ID_COL, TARGET) if c in frame.columns])
    missing = [col for col in FEATURE_COLS if col not in X.columns]
    if missing:
        raise ValueError(f"Colonnes explicatives manquantes : {sorted(missing)}")
    proba = np.asarray(model.predict_proba(X.loc[:, FEATURE_COLS]), dtype=float)
    classes = [str(c) for c in getattr(model, "classes_", [0, 1])]
    yes_index = classes.index("Yes") if "Yes" in classes else classes.index("1")
    return proba[:, yes_index]


def build_drift_report(
    reference: Any,
    current: Any,
    psi_threshold: float = PSI_THRESHOLD,
    alpha: float = KS_ALPHA,
    bins: int = 10,
) -> pd.DataFrame:
    """Tableau à une ligne : PSI, KS, seuils et décision d'alerte."""
    ref = _scores(reference)
    cur = _scores(current)
    if not 0.0 < psi_threshold:
        raise ValueError("psi_threshold doit être positif")
    if not 0.0 < alpha < 1.0:
        raise ValueError("alpha doit appartenir à (0, 1)")

    psi = population_stability_index(ref, cur, bins=bins)
    ks = kolmogorov_smirnov(ref, cur)
    psi_alert = bool(psi >= psi_threshold)
    ks_alert = bool(ks["pvalue"] < alpha)
    return pd.DataFrame([{
        "variable": "probability_yes",
        "psi": psi,
        "psi_threshold": float(psi_threshold),
        "ks_statistic": ks["statistic"],
        "ks_pvalue": ks["pvalue"],
        "alpha": float(alpha),
        "psi_alert": psi_alert,
        "ks_alert": ks_alert,
        "alert": psi_alert or ks_alert,
        "n_reference": int(ref.size),
        "n_current": int(cur.size),
        "reference_mean": float(ref.mean()),
        "current_mean": float(cur.mean()),
    }])
