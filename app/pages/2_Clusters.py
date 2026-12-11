from pathlib import Path

import pandas as pd
import streamlit as st

# Project root paths
ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "reports" / "figures"

st.set_page_config(page_title="Clusters", page_icon="🧩", layout="wide")


@st.cache_data
def load_clusters():
    return pd.read_csv(PROCESSED / "movie_clusters.csv")


@st.cache_data
def load_summary():
    # The cluster number is saved as the index column
    return pd.read_csv(PROCESSED / "movie_clusters_summary.csv", index_col=0)


clusters = load_clusters()
summary = load_summary()

st.title("🧩 Movie Clusters (K-Means)")
st.write(
    "K-Means groups movies with similar genres, average ratings and rating counts. "
    "Movies with at least 50 ratings are included."
)

# Summary table
st.subheader("Cluster summary")
st.dataframe(summary.round(2), width="stretch")

# Saved charts from Phase 5
st.subheader("Cluster visualization")
c1, c2 = st.columns(2)

pca_path = FIGURES / "08_movie_clusters_pca.png"
elbow_path = FIGURES / "07_elbow_method.png"

if pca_path.exists():
    c1.image(str(pca_path), caption="Movie clusters (PCA 2D view)", width="stretch")
else:
    c1.warning("PCA chart not found. Run Phase 5 Step 6 first.")

if elbow_path.exists():
    c2.image(str(elbow_path), caption="Elbow method", width="stretch")
else:
    c2.warning("Elbow chart not found. Run Phase 5 Step 4 first.")

# Explore one cluster
st.subheader("Explore a cluster")

cluster_ids = sorted(clusters["cluster"].unique())
selected = st.selectbox(
    "Choose a cluster",
    options=cluster_ids,
    format_func=lambda c: f"Cluster {c}: {summary.loc[c, 'top_genres']}",
)

members = clusters[clusters["cluster"] == selected].sort_values("rating_count", ascending=False)

m1, m2, m3 = st.columns(3)
m1.metric("Movies in this cluster", len(members))
m2.metric("Average rating", round(members["avg_rating"].mean(), 2))
m3.metric("Top genres", summary.loc[selected, "top_genres"])

st.dataframe(
    members[["title", "genres", "avg_rating", "rating_count"]].round(2),
    width="stretch",
    hide_index=True,
)