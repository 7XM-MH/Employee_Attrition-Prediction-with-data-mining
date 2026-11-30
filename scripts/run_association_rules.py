"""Extrait les règles d'association et produit un graphique lisible.

Usage : python scripts/run_association_rules.py
Sorties : results/association_rules.csv, reports/figures/43_association_rules.png
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.association_rules import mine_rules, summarize_rules  # noqa: E402
from src.preprocessing import load_raw  # noqa: E402

DATA = ROOT / "data" / "raw" / "Employee_Attrition_DataSet.csv"
RESULTS = ROOT / "results"
FIGURES = ROOT / "reports" / "figures"


def plot_rules(rules: pd.DataFrame, path: Path, top_n: int = 12) -> Path:
    """Barres horizontales des meilleures règles, annotées support/confiance."""
    subset = rules.head(top_n).iloc[::-1]
    labels = [f"{row.antecedent} → {row.consequent}" for row in subset.itertuples()]
    fig, ax = plt.subplots(figsize=(11, 0.55 * max(len(subset), 4) + 1.5))
    bars = ax.barh(labels, subset["lift"], color="#22D3EE", alpha=0.85)
    ax.set_xlabel("Lift")
    ax.set_title("Règles d'association — top par lift")
    ax.grid(axis="x", alpha=0.25)
    for bar, row in zip(bars, subset.itertuples()):
        ax.text(
            bar.get_width(), bar.get_y() + bar.get_height() / 2,
            f"  s={row.support:.3f} · c={row.confidence:.3f}",
            va="center", fontsize=8,
        )
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    return path


def main() -> None:
    raw = load_raw(DATA)
    rules = mine_rules(raw, min_support=0.05, min_confidence=0.10, max_rules=100, q=4)
    if rules.empty:
        raise RuntimeError("Aucune règle ne satisfait les seuils demandés")

    RESULTS.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS / "association_rules.csv"
    rules.round(6).to_csv(csv_path, index=False)
    fig_path = plot_rules(rules, FIGURES / "43_association_rules.png")

    print(f"Règles extraites : {len(rules)}")
    print(f"Résumé : {summarize_rules(rules)}")
    print(f"Écrit : {csv_path.relative_to(ROOT)}")
    print(f"Écrit : {fig_path.relative_to(ROOT)}")
    print(rules.head(10).to_string(index=False))


if __name__ == "__main__":
    main()
