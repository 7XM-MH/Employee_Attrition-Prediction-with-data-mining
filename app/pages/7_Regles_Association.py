"""Page 7 — Règles d'association: lecture interactive du rapport versionné."""
from pathlib import Path
import sys

import pandas as pd
import plotly.express as px
import streamlit as st

# Ensure project root is on sys.path for imports
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

st.set_page_config(
    page_title="Règles d'association — Attrition RH",
    page_icon="🔗",
    layout="wide",
)

from app.theme import apply_theme, footer_html, page_divider_html
from app.utils import (
    COLOR_NO,
    COLOR_WARN,
    PRIMARY_COLOR,
    SECONDARY_COLOR,
    get_plotly_template,
    kpi_card,
    load_css,
    render_sidebar,
    section_header,
    show_missing_artifact_warning,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
RULES_PATH = PROJECT_ROOT / "results" / "association_rules.csv"
REQUIRED_COLUMNS = {
    "antecedent",
    "consequent",
    "support",
    "confidence",
    "lift",
    "antecedent_support",
    "consequent_support",
    "transactions",
}


@st.cache_data(show_spinner=False)
def load_association_rules(path: str) -> pd.DataFrame | None:
    """Read the versioned association-rule report without recomputing it."""
    artifact = Path(path)
    if not artifact.exists():
        return None
    try:
        return pd.read_csv(artifact)
    except Exception:
        return None


load_css()
apply_theme()
render_sidebar(df=None, show_filters=False)

st.title("🔗 Règles d'association")
st.markdown(page_divider_html(), unsafe_allow_html=True)
st.caption(
    "Co-occurrences descriptives entre les 12 variables explicatives. "
    "Aucune cible ni identifiant n'entre dans l'extraction."
)

rules = load_association_rules(str(RULES_PATH))
if rules is None:
    show_missing_artifact_warning(
        "results/association_rules.csv",
        "python scripts/run_association_rules.py",
    )
    st.markdown(
        footer_html(
            "Console RH académique · Données synthétiques · "
            "<strong>Aucune décision RH automatisée</strong>"
        ),
        unsafe_allow_html=True,
    )
    st.stop()

missing_columns = sorted(REQUIRED_COLUMNS.difference(rules.columns))
if missing_columns:
    st.error(
        "Le rapport des règles ne respecte pas le contrat attendu. "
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

section_header(
    "Vue d'ensemble des règles",
    "Support, confiance et lift calculés sur le jeu synthétique de 10 000 employés",
    icon="📊",
)

c1, c2, c3, c4 = st.columns(4)
with c1:
    kpi_card(
        "Règles retenues",
        f"{len(rules):,}",
        delta=f"{int(rules['transactions'].max()):,} transactions max.",
        border_color=PRIMARY_COLOR,
    )
with c2:
    kpi_card(
        "Lift maximal",
        f"{rules['lift'].max():.4f}",
        delta="Association la plus forte",
        border_color=COLOR_NO,
    )
with c3:
    kpi_card(
        "Support maximal",
        f"{rules['support'].max():.4f}",
        delta="Couverture la plus large",
        border_color=SECONDARY_COLOR,
    )
with c4:
    kpi_card(
        "Confiance moyenne",
        f"{rules['confidence'].mean():.4f}",
        delta="P(conséquent | antécédent)",
        border_color=COLOR_WARN,
    )

section_header(
    "Exploration interactive",
    "Filtrez les règles puis inspectez les plus fortes associations",
    icon="🎛️",
)

f1, f2, f3 = st.columns(3)
with f1:
    min_support = st.slider(
        "Support minimum",
        min_value=0.0,
        max_value=max(float(rules["support"].max()), 0.001),
        value=0.0,
        step=0.005,
        format="%.4f",
        help="Proportion des transactions contenant à la fois l'antécédent et le conséquent.",
    )
with f2:
    min_confidence = st.slider(
        "Confiance minimum",
        min_value=0.0,
        max_value=max(float(rules["confidence"].max()), 0.001),
        value=0.0,
        step=0.01,
        format="%.4f",
        help="Probabilité conditionnelle P(conséquent | antécédent).",
    )
with f3:
    min_lift = st.slider(
        "Lift minimum",
        min_value=0.0,
        max_value=max(float(rules["lift"].max()), 1.0),
        value=1.0,
        step=0.05,
        format="%.4f",
        help="Un lift supérieur à 1 indique une association plus fréquente que le hasard.",
    )

search = st.text_input(
    "Rechercher dans l'antécédent ou le conséquent",
    placeholder="Ex. OverTime, JobLevel=4, MonthlyIncome=Q4",
    help="La recherche est insensible à la casse.",
)

mask = (
    (rules["support"] >= min_support)
    & (rules["confidence"] >= min_confidence)
    & (rules["lift"] >= min_lift)
)
if search.strip():
    needle = search.strip().lower()
    mask &= (
        rules["antecedent"].astype(str).str.lower().str.contains(needle, regex=False)
        | rules["consequent"].astype(str).str.lower().str.contains(needle, regex=False)
    )

filtered = rules.loc[mask].sort_values(
    ["lift", "confidence", "support"],
    ascending=False,
).reset_index(drop=True)

st.caption(f"{len(filtered):,} règle(s) affichée(s) sur {len(rules):,}.")

if filtered.empty:
    st.info("Aucune règle ne correspond aux filtres sélectionnés. Ajustez les seuils ou la recherche.")
else:
    display_df = filtered.copy()
    display_df.insert(0, "Règle", display_df["antecedent"] + " → " + display_df["consequent"])
    display_df = display_df[
        [
            "Règle",
            "antecedent",
            "consequent",
            "support",
            "confidence",
            "lift",
            "antecedent_support",
            "consequent_support",
            "transactions",
        ]
    ]

    st.markdown("##### Tableau triable des règles")
    st.dataframe(
        display_df,
        use_container_width=True,
        hide_index=True,
        column_config={
            "Règle": st.column_config.TextColumn("Règle", width="large"),
            "antecedent": st.column_config.TextColumn("Antécédent", width="medium"),
            "consequent": st.column_config.TextColumn("Conséquent", width="medium"),
            "support": st.column_config.NumberColumn("Support", format="%.4f"),
            "confidence": st.column_config.NumberColumn("Confiance", format="%.4f"),
            "lift": st.column_config.NumberColumn("Lift", format="%.4f"),
            "antecedent_support": st.column_config.NumberColumn("Support antécédent", format="%.4f"),
            "consequent_support": st.column_config.NumberColumn("Support conséquent", format="%.4f"),
            "transactions": st.column_config.NumberColumn("Transactions", format="%d"),
        },
    )

    top_rules = filtered.nlargest(min(15, len(filtered)), "lift").sort_values("lift")
    top_rules = top_rules.assign(
        rule=top_rules["antecedent"] + " → " + top_rules["consequent"]
    )
    fig = px.bar(
        top_rules,
        x="lift",
        y="rule",
        orientation="h",
        text="lift",
        color="lift",
        color_continuous_scale=["#1F2C44", PRIMARY_COLOR],
        title="Top règles par lift",
    )
    fig.update_traces(texttemplate="%{text:.3f}", textposition="outside", cliponaxis=False)
    fig.update_layout(
        template=get_plotly_template(),
        height=max(420, 28 * len(top_rules)),
        margin=dict(t=60, b=30, l=20, r=70),
        xaxis_title="Lift",
        yaxis_title="",
        coloraxis_showscale=False,
    )
    st.plotly_chart(fig, use_container_width=True)

st.markdown(
    footer_html(
        "Console RH académique · Données synthétiques · "
        "<strong>Aucune décision RH automatisée</strong>"
    ),
    unsafe_allow_html=True,
)

with st.expander("Lecture des métriques et limites", expanded=False):
    st.markdown(
        """
        - **Support** : proportion des transactions contenant l'antécédent et le conséquent.
        - **Confiance** : P(conséquent | antécédent), estimée sur les transactions observées.
        - **Lift** : confiance divisée par le support du conséquent. Une valeur supérieure à 1
          signale une co-occurrence plus fréquente que le hasard.

        Les règles décrivent des co-occurrences structurelles et ne prouvent aucune causalité.
        Elles ne constituent pas une recommandation RH. La méthodologie complète est décrite
        dans `docs/ASSOCIATION_DRIFT.md`.
        """
    )
