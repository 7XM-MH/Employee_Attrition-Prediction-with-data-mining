"""Règles d'association déterministes sur les 12 variables explicatives.

Aucune cible ni identifiant n'alimente les transactions : la discrétisation ne
consulte que ``src.preprocessing.FEATURE_COLS``. Les bornes quantiles sont
calculées sur le jeu fourni, puis figées par des libellés ``Q1`` … ``Qn`` ; le
même jeu produit donc toujours les mêmes items et les mêmes règles.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd

from .preprocessing import (
    BINARY_COLS,
    FEATURE_COLS,
    ID_COL,
    NOMINAL_COLS,
    NUMERIC_COLS,
    ORDINAL_COLS,
    TARGET,
)


def _business_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Ne garde que les 12 variables métier, dans l'ordre canonique."""
    if ID_COL in df.columns or TARGET in df.columns:
        # Garde-fou : même un appelant imprudent ne peut pas introduire la cible
        # ou l'identifiant dans les transactions.
        df = df.drop(columns=[c for c in (ID_COL, TARGET) if c in df.columns])
    missing = [col for col in FEATURE_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Colonnes explicatives manquantes : {sorted(missing)}")
    return df.loc[:, FEATURE_COLS].copy()


def discretize_features(df: pd.DataFrame, q: int = 4) -> pd.DataFrame:
    """Transforme les 12 features en libellés d'items déterministes.

    - quantitatives : ``q`` classes quantile, libellées ``Colonne=Q1`` … ;
    - ordinales et binaires : valeur entière conservée, ``Colonne=3`` ;
    - nominale : modalité exacte, ``Department=Sales``.

    Les valeurs manquantes deviennent explicitement ``Colonne=Missing``.
    """
    if q < 2:
        raise ValueError("q doit être au moins égal à 2")

    frame = _business_frame(df)
    out = pd.DataFrame(index=frame.index)

    for col in NUMERIC_COLS:
        values = pd.to_numeric(frame[col], errors="coerce")
        finite = values.dropna().to_numpy(dtype=float)
        if finite.size:
            cuts = np.unique(np.quantile(finite, np.linspace(0.0, 1.0, q + 1)[1:-1]))
        else:
            cuts = np.array([], dtype=float)
        edges = np.concatenate(([-np.inf], cuts, [np.inf]))
        labels = [f"Q{i + 1}" for i in range(len(edges) - 1)]
        binned = pd.cut(values, bins=edges, labels=labels, include_lowest=True)
        out[col] = col + "=" + binned.astype(str)

    for col in ORDINAL_COLS + BINARY_COLS:
        values = pd.to_numeric(frame[col], errors="coerce").astype("Int64").astype(str)
        out[col] = col + "=" + values

    for col in NOMINAL_COLS:
        values = frame[col].astype("string").str.strip().astype(str)
        out[col] = col + "=" + values

    return out.replace({"nan": "Missing", "<NA>": "Missing", "None": "Missing"})


def mine_rules(
    df: pd.DataFrame,
    min_support: float = 0.05,
    min_confidence: float = 0.10,
    max_rules: int = 100,
    q: int = 4,
) -> pd.DataFrame:
    """Extrait des règles 1 → 1 avec support, confiance et lift.

    Seules les paires d'items issus de deux variables différentes sont testées,
    ce qui évite les règles triviales entre classes d'une même colonne.
    """
    if not 0.0 < min_support <= 1.0:
        raise ValueError("min_support doit appartenir à (0, 1]")
    if not 0.0 < min_confidence <= 1.0:
        raise ValueError("min_confidence doit appartenir à (0, 1]")
    if max_rules < 1:
        raise ValueError("max_rules doit être au moins égal à 1")

    items = discretize_features(df, q=q)
    columns = pd.unique(items.to_numpy().ravel()).tolist()
    boolean = pd.DataFrame({item: items.eq(item).any(axis=1) for item in columns})
    support = boolean.mean()

    frequent = sorted(support[support >= min_support].index)
    source = {item: item.split("=", 1)[0] for item in columns}
    rows: list[dict] = []

    for left, right in combinations(frequent, 2):
        if source[left] == source[right]:
            continue
        pair_support = float((boolean[left] & boolean[right]).mean())
        if pair_support < min_support:
            continue
        for antecedent, consequent in ((left, right), (right, left)):
            confidence = pair_support / float(support[antecedent])
            if confidence < min_confidence:
                continue
            lift = confidence / float(support[consequent])
            rows.append({
                "antecedent": antecedent,
                "consequent": consequent,
                "support": pair_support,
                "confidence": confidence,
                "lift": lift,
                "antecedent_support": float(support[antecedent]),
                "consequent_support": float(support[consequent]),
                "transactions": int((boolean[left] & boolean[right]).sum()),
            })

    if not rows:
        return pd.DataFrame(columns=[
            "antecedent", "consequent", "support", "confidence", "lift",
            "antecedent_support", "consequent_support", "transactions",
        ])

    rules = pd.DataFrame(rows).sort_values(
        ["lift", "confidence", "support", "antecedent", "consequent"],
        ascending=[False, False, False, True, True],
        ignore_index=True,
    )
    return rules.head(max_rules).reset_index(drop=True)


def summarize_rules(rules: pd.DataFrame) -> dict:
    """Statistiques lisibles pour le rapport de régénération."""
    if rules.empty:
        return {"rules": 0, "max_lift": None, "mean_confidence": None}
    return {
        "rules": int(len(rules)),
        "max_lift": float(rules["lift"].max()),
        "mean_confidence": float(rules["confidence"].mean()),
    }
