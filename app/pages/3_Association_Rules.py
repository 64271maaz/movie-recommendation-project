from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

st.set_page_config(page_title="Association Rules", page_icon="🔗", layout="wide")


@st.cache_data
def load_rules():
    return pd.read_csv(PROCESSED / "association_rules.csv")


rules = load_rules()

st.title("🔗 Association Rules (Apriori)")
st.write(
    "Rules show which movies are often liked together by the same users. "
    "Confidence, support and lift show how strong each rule is. "
    "Lift above 1 means the movies are liked together more often than by chance."
)

# Sidebar filters
st.sidebar.header("Filters")
min_conf = st.sidebar.slider("Minimum confidence", 0.0, 1.0, 0.5, step=0.05)
# The saved file only has rules with lift above 1.2
min_lift = st.sidebar.slider("Minimum lift", 1.2, 3.0, 1.2, step=0.05)
movie_filter = st.sidebar.text_input("Movie name contains", placeholder="For example: Alien")

filtered = rules[(rules["confidence"] >= min_conf) & (rules["lift"] >= min_lift)]

if movie_filter.strip():
    in_rule = (
        filtered["antecedents"].str.contains(movie_filter, case=False, regex=False)
        | filtered["consequents"].str.contains(movie_filter, case=False, regex=False)
    )
    filtered = filtered[in_rule]

m1, m2, m3 = st.columns(3)
m1.metric("Rules shown", len(filtered))
m2.metric("Highest lift", round(filtered["lift"].max(), 2) if len(filtered) else "-")
m3.metric(
    "Average confidence",
    f"{filtered['confidence'].mean():.0%}" if len(filtered) else "-",
)

st.subheader("Rules table")
st.dataframe(
    filtered[["antecedents", "consequents", "support", "confidence", "lift"]]
    .sort_values("lift", ascending=False)
    .round(3),
    width="stretch",
    hide_index=True,
)

st.subheader("Top 10 rules by lift")
chart_path = FIGURES / "09_top_association_rules.png"
if chart_path.exists():
    st.image(str(chart_path), caption="Top 10 association rules (Phase 5 chart)", width="stretch")
else:
    st.warning("Chart not found. Run Phase 5 Step 10 first.")