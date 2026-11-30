"""Exporte les meilleurs hyperparamètres dans un JSON lisible et versionné.

Usage : python scripts/export_hyperparameters.py

Sources :
- results/cv_summary.csv (analyse étendue, produit par train_models.py) ;
- results/best_hyperparameters.json (pipeline du guide, produit par
  train_pipeline.py, ignoré par Git mais régénérable).

Sortie : docs/best_hyperparameters.json (instantané versionné, lisible).
"""
from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

RESULTS = ROOT / "results"
OUTPUT = ROOT / "docs" / "best_hyperparameters.json"


def _plain(value: Any) -> Any:
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    return value


_NP_SCALAR = re.compile(r"np\.(?:float64|float32|int64|int32|bool_)\(([^()]*)\)")


def _parse_params(raw: str) -> dict:
    """Analyse un dictionnaire sérialisé, en retirant les wrappers numpy."""
    cleaned = _NP_SCALAR.sub(r"\1", str(raw))
    try:
        return _plain(ast.literal_eval(cleaned))
    except (ValueError, SyntaxError) as exc:
        raise ValueError(f"Hyperparamètres illisibles : {raw!r}") from exc


def _read_summary(path: Path) -> dict:
    frame = pd.read_csv(path, index_col=0)
    column = next(c for c in frame.columns if "hyperparam" in c)
    return {str(model): _parse_params(raw) for model, raw in frame[column].items()}


def build_document() -> dict:
    summary_path = RESULTS / "cv_summary.csv"
    if not summary_path.exists():
        raise FileNotFoundError(f"Résumé CV introuvable : {summary_path}. Lancez scripts/train_models.py")

    document = {
        "description": "Meilleurs hyperparamètres obtenus par validation croisée",
        "seed": 42,
        "sources": ["scripts/train_pipeline.py", "scripts/train_models.py"],
        "pipeline_du_guide": {},
        "analyse_etendue": _read_summary(summary_path),
    }
    guide_path = RESULTS / "best_hyperparameters.json"
    if guide_path.exists():
        document["pipeline_du_guide"] = _plain(
            json.loads(guide_path.read_text(encoding="utf-8"))
        )
    return document


def main() -> None:
    document = build_document()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(f"Écrit : {OUTPUT.relative_to(ROOT)}")
    print(f"Configurations guide : {len(document['pipeline_du_guide'])}")
    print(f"Configurations étendues : {len(document['analyse_etendue'])}")


if __name__ == "__main__":
    main()
