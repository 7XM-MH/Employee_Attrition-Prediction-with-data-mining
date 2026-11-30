"""Page 8 — Surveillance du drift: lecture du rapport PSI / KS versionné."""
from pathlib import Path
import sys

import pandas as pd
import streamlit as st

# Ensure project root is on sys.path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

st.set_page_config(
    page_title="Surveillance du drift — Attrition RH",
    page_icon="📡",
    layout="wide",
)

from app.theme import apply_theme, footer_html, page_divider_html
from app.utils import (
    COLOR_NO,
    COLOR_WARN,
    COLOR_YES,
    PRIMARY_COLOR,
    SECONDARY_COLOR,
    kpi_card,
    load_css,
    render_sidebar,
    section_header,
    show_missing_artifact_warning,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DRIFT_PATH = PROJECT_ROOT / "results" / "drift_report.csv"
DRIFT_FIGURE = PROJECT_ROOT / "reports" / "figures" / "44_drift_probabilities.png"
REQUIRED_COLUMNS = {
    "variable",
    "psi",
    "psi_threshold",
    "ks_statistic",
    "ks_pvalue",
    "alpha",
    "psi_alert",
    "ks_alert",
    "alert",
    "n_reference",
    "n_current",
    "reference_mean",
    "current_mean",
}


@st.cache_data(show_spinner=False)
def load_drift_report(path: str) -> pd.DataFrame | None:
    """Read the versioned drift report without recomputing PSI or KS."""
    artifact = Path(path)
    if not artifact.exists():
        return None
    try:
        return pd.read_csv(artifact)
    except Exception:
        return None


def _badge(label: str, tone: str) -> None:
    """Render a compact, readable status badge."""
    palette = {
        "stable": (COLOR_NO, "🟢"),
        "watch": (COLOR_WARN, "🟡"),
        "alert": (COLOR_YES, "🔴"),
    }
    color, icon = palette[tone]
    st.markdown(
        (
            '<span style="display:inline-flex;align-items:center;gap:0.45rem;'
            f'border:1px solid {color};color:{color};border-radius:999px;'
            'padding:0.35rem 0.8rem;font-family:monospace;font-size:0.82rem;'
            f'font-weight:600;background:color-mix(in srgb, {color} 10%, transparent);">'
            f"{icon} {label}</span>"
        ),
        unsafe_allow_html=True,
    )


def _psi_tone(psi: float) -> tuple[str, str]:
    if psi < 0.10:
        return "stable", "PSI stable"
    if psi <= 0.20:
        return "watch", "PSI à surveiller"
    return "alert", "PSI en alerte"


load_css()
apply_theme()
render_sidebar(df=None, show_filters=False)

st.title("📡 Surveillance du drift")
st.markdown(page_divider_html(), unsafe_allow_html=True)
st.caption(
    "Contrôle de stabilité des probabilités de la classe Yes. "
    "Le rapport est lu tel quel : aucun score n'est recalculé dans l'interface."
)

report = load_drift_report(str(DRIFT_PATH))
if report is None:
    show_missing_artifact_warning(
        "results/drift_report.csv",
        "python scripts/monitor_drift.py",
    )
    st.markdown(
        footer_html(
            "Console RH académique · Données synthétiques · "
            "<strong>Aucune décision RH automatisée</strong>"
        ),
        unsafe_allow_html=True,
    )
    st.stop()

missing_columns = sorted(REQUIRED_COLUMNS.difference(report.columns))
if missing_columns:
    st.error(
        "Le rapport de drift ne respecte pas le contrat attendu. "
        f"Colonnes manquantes : {', '.join(missing_columns)}."
    )
    st.markdown(
        footer_html(
            "Console RH académique · Données synthétiques · "
            "<strong>Aucune décision RH automatisée</strong>"
        ),
        unsafe_allow_html=True,
    )
    st.stop()

primary = report.iloc[0]

section_header(
    "État de la surveillance",
    "Comparaison de la distribution de référence et de la fenêtre courante",
    icon="🩺",
)

st.markdown(f"##### Variable suivie : `{primary['variable']}`")
badge_col1, badge_col2 = st.columns(2)
psi_tone, psi_label = _psi_tone(float(primary["psi"]))
ks_alert = float(primary["ks_pvalue"]) < float(primary["alpha"])
with badge_col1:
    _badge(f"{psi_label} · {float(primary['psi']):.4f}", psi_tone)
with badge_col2:
    if ks_alert:
        _badge(f"KS en alerte · p = {float(primary['ks_pvalue']):.4f}", "alert")
    else:
        _badge(f"KS stable · p = {float(primary['ks_pvalue']):.4f}", "stable")

st.markdown("<br>", unsafe_allow_html=True)

psi_color = {"stable": COLOR_NO, "watch": COLOR_WARN, "alert": COLOR_YES}[psi_tone]

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card("PSI", f"{float(primary['psi']):.4f}", border_color=psi_color)
with c2:
    kpi_card("Seuil PSI", f"{float(primary['psi_threshold']):.2f}", delta="Alerte au-delà", border_color=PRIMARY_COLOR)
with c3:
    kpi_card("Statistique KS", f"{float(primary['ks_statistic']):.4f}", border_color=SECONDARY_COLOR)
with c4:
    kpi_card("p-value KS", f"{float(primary['ks_pvalue']):.4f}", border_color=COLOR_YES if ks_alert else COLOR_NO)

k1, k2, k3, k4, k5 = st.columns(5)
with k1:
    kpi_card("Alpha KS", f"{float(primary['alpha']):.2f}", border_color=PRIMARY_COLOR)
with k2:
    kpi_card("Référence", f"{int(primary['n_reference']):,}", delta="effectif", border_color=SECONDARY_COLOR)
with k3:
    kpi_card("Courant", f"{int(primary['n_current']):,}", delta="effectif", border_color=SECONDARY_COLOR)
with k4:
    kpi_card("Moyenne réf.", f"{float(primary['reference_mean']):.4f}", border_color=COLOR_NO)
with k5:
    kpi_card("Moyenne cour.", f"{float(primary['current_mean']):.4f}", border_color=COLOR_NO)

if report["alert"].astype(bool).any():
    st.error(
        "Une alerte de dérive est présente dans le rapport. "
        "Analysez la variable concernée avant toute réutilisation du modèle."
    )
else:
    st.success(
        "Aucune alerte sur la fenêtre analysée : PSI sous son seuil et KS non significatif. "
        "Ce résultat ne garantit pas l'absence de dérive future."
    )

section_header(
    "Lecture des indicateurs",
    "Deux contrôles complémentaires sur les probabilités prédites",
    icon="📚",
)

st.markdown(
    """
    - **PSI (Population Stability Index)** compare la distribution de référence à la
      distribution courante. Les repères usuels sont : `< 0,10` stable,
      `0,10 à 0,20` à surveiller, `> 0,20` alerte.
    - **KS (Kolmogorov-Smirnov)** teste l'égalité des distributions. Une p-value
      inférieure à `alpha` signale une différence statistiquement détectable.

    Le PSI est privilégié lorsque les probabilités sont concentrées près de zéro,
    comme c'est le cas avec une classe positive minoritaire. Une alerte n'est pas
    une preuve de dégradation métier : elle invite à analyser la fenêtre courante.
    """
)

if DRIFT_FIGURE.exists():
    st.markdown("##### Figure de contrôle des probabilités")
    st.image(
        str(DRIFT_FIGURE),
        caption="Distribution des probabilités Yes — référence vs fenêtre courante",
        use_container_width=True,
    )
else:
    show_missing_artifact_warning(
        "reports/figures/44_drift_probabilities.png",
        "python scripts/monitor_drift.py",
    )

section_header(
    "Rapport détaillé",
    "Valeurs et alertes telles qu'écrites par le script de surveillance",
    icon="📋",
)

for _, row in report.iterrows():
    tone, label = _psi_tone(float(row["psi"]))
    ks_row_alert = float(row["ks_pvalue"]) < float(row["alpha"])
    st.markdown(f"**`{row['variable']}`**")
    row_col1, row_col2 = st.columns(2)
    with row_col1:
        _badge(f"{label} · {float(row['psi']):.4f}", tone)
    with row_col2:
        if ks_row_alert:
            _badge(f"KS en alerte · p = {float(row['ks_pvalue']):.4f}", "alert")
        else:
            _badge(f"KS stable · p = {float(row['ks_pvalue']):.4f}", "stable")

st.dataframe(
    report,
    use_container_width=True,
    hide_index=True,
    column_config={
        "variable": st.column_config.TextColumn("Variable"),
        "psi": st.column_config.NumberColumn("PSI", format="%.4f"),
        "psi_threshold": st.column_config.NumberColumn("Seuil PSI", format="%.2f"),
        "ks_statistic": st.column_config.NumberColumn("Statistique KS", format="%.4f"),
        "ks_pvalue": st.column_config.NumberColumn("p-value KS", format="%.4f"),
        "alpha": st.column_config.NumberColumn("Alpha", format="%.2f"),
        "psi_alert": st.column_config.CheckboxColumn("Alerte PSI"),
        "ks_alert": st.column_config.CheckboxColumn("Alerte KS"),
        "alert": st.column_config.CheckboxColumn("Alerte globale"),
        "n_reference": st.column_config.NumberColumn("n référence", format="%d"),
        "n_current": st.column_config.NumberColumn("n courant", format="%d"),
        "reference_mean": st.column_config.NumberColumn("Moyenne réf.", format="%.4f"),
        "current_mean": st.column_config.NumberColumn("Moyenne cour.", format="%.4f"),
    },
)

st.info(
    "La fenêtre courante de ce rapport est un contrôle de bon fonctionnement du mécanisme, "
    "pas une preuve d'absence de dérive en production. Pour un suivi réel, remplacer la "
    "fenêtre par un lot daté postérieur à la mise en service, puis relancer le script."
)

st.markdown(
    footer_html(
        "Console RH académique · Données synthétiques · "
        "<strong>Aucune décision RH automatisée</strong>"
    ),
    unsafe_allow_html=True,
)

with st.expander("Méthodologie et limites", expanded=False):
    st.markdown(
        """
        Le PSI est calculé sur dix tranches apprises sur la référence, avec un epsilon
        pour éviter les divisions par zéro. Le test KS à deux échantillons compare les
        scores de référence et les scores courants. L'alerte globale est le OU logique
        des deux contrôles.

        Ces indicateurs surveillent la dérive des scores, pas directement la relation
        entre les variables et la cible. La méthodologie complète et les limites sont
        décrites dans `docs/ASSOCIATION_DRIFT.md`.
        """
    )
