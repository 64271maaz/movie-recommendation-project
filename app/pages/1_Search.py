import sys
from pathlib import Path

import streamlit as st

# Add project root to Python path so src/recommender.py can be imported
ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from src.recommender import MovieRecommender

st.set_page_config(page_title="Search", page_icon="🔍", layout="wide")


@st.cache_resource(show_spinner="Loading the model. The first time may take 30 to 60 seconds...")
def get_recommender():
    return MovieRecommender()


rec = get_recommender()

st.title("🔍 Movie Search and Recommendations")

# Sidebar settings
st.sidebar.header("Settings")
top_n = st.sidebar.slider("Number of recommendations", 5, 20, 10)
min_ratings = st.sidebar.slider("Minimum ratings (for each movie)", 0, 500, 50, step=10)

# Movie list (you can type to search)
title_to_id = dict(zip(rec.movies["title"], rec.movies["movie_id"]))
choice = st.selectbox(
    "Choose a movie or type its name",
    options=sorted(title_to_id.keys()),
    index=None,
    placeholder="For example: Toy Story (1995)",
)

if choice is None:
    st.info("Select a movie from the list above.")
    st.stop()

movie_id = title_to_id[choice]
movie = rec.movies[rec.movies["movie_id"] == movie_id].iloc[0]

st.subheader(movie["title"])
c1, c2, c3 = st.columns(3)
c1.metric("Genres", movie["genres"].replace("|", ", "))
c2.metric("Average rating", round(movie["avg_rating"], 2))
c3.metric("Total ratings", int(movie["rating_count"]))

left, right = st.columns(2)

with left:
    st.markdown("### Content-based (genre similarity)")
    st.dataframe(
        rec.similar_content(movie_id, top_n, min_ratings)
        .round(3)
        .drop(columns=["movie_id"]),
        width="stretch",
        hide_index=True,
    )

with right:
    st.markdown("### Collaborative (user rating similarity)")
    st.dataframe(
        rec.similar_collaborative(movie_id, top_n, min_ratings)
        .round(3)
        .drop(columns=["movie_id"]),
        width="stretch",
        hide_index=True,
    )