from pathlib import Path
import pandas as pd
import streamlit as st

# Build paths from the project root, so the app runs from any folder
ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Movie Recommendation System", page_icon="🎬", layout="wide")


@st.cache_data
def load_movies():
    return pd.read_csv(PROCESSED / "movies_clean.csv")


@st.cache_data
def load_evaluation():
    return pd.read_csv(PROCESSED / "evaluation_results.csv")


movies = load_movies()
evaluation = load_evaluation()

st.title("🎬 Movie Recommendation System")
st.write(
    "This app recommends movies based on the MovieLens 1M dataset. "
    "It shows movie clusters, explains association rules, "
    "and compares the performance of different models."
)

col1, col2, col3 = st.columns(3)
col1.metric("Total movies", f"{len(movies):,}")
col2.metric("Genres", movies["genres"].str.split("|").explode().nunique())
col3.metric("Models compared", len(evaluation))

st.subheader("Model comparison")
st.dataframe(evaluation.round(4), width="stretch", hide_index=True)

st.info("Use the sidebar to open the other pages.")