from pathlib import Path

import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent.parent
PROCESSED = ROOT / "data" / "processed"

st.set_page_config(page_title="Analytics Dashboard", page_icon="📊", layout="wide")


@st.cache_data(show_spinner="Loading ratings. The first time may take 20 to 30 seconds...")
def load_ratings():
    ratings = pd.read_csv(PROCESSED / "ratings_slim.csv")
    movies = pd.read_csv(PROCESSED / "movies_clean.csv", usecols=["movie_id", "clean_title", "genres"])
    users = pd.read_csv(PROCESSED / "users_clean.csv")
    return ratings.merge(movies, on="movie_id", how="left").merge(users, on="user_id", how="left")


ratings = load_ratings()

st.title("📊 Analytics Dashboard")
st.write("Overview of how users rated movies in the MovieLens 1M dataset.")

# Sidebar filter
st.sidebar.header("Filters")
gender = st.sidebar.selectbox("Gender", ["All", "F", "M"])

data = ratings if gender == "All" else ratings[ratings["gender"] == gender]

# Key numbers
m1, m2, m3, m4 = st.columns(4)
m1.metric("Total ratings", f"{len(data):,}")
m2.metric("Users", f"{data['user_id'].nunique():,}")
m3.metric("Movies rated", f"{data['movie_id'].nunique():,}")
m4.metric("Average rating", round(data["rating"].mean(), 2))

# 1. Genre popularity
st.subheader("Genre popularity (number of ratings)")
genre_df = data[["genres", "rating"]].copy()
genre_df["genre"] = genre_df["genres"].str.split("|")
genre_df = genre_df.explode("genre")

genre_stats = (
    genre_df.groupby("genre")
    .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
    .sort_values("rating_count", ascending=False)
    .round(2)
)
st.bar_chart(genre_stats["rating_count"])

with st.expander("Genre table (count and average rating)"):
    st.dataframe(genre_stats, width="stretch")

# 2. Rating distribution
st.subheader("Rating distribution")
rating_counts = data["rating"].value_counts().sort_index()
st.bar_chart(rating_counts)

# 3. Ratings per user
st.subheader("How many ratings each user gave")
user_counts = data.groupby("user_id").size()
bins = [0, 20, 50, 100, 200, 500, 1000, 100000]
labels = ["1-20", "21-50", "51-100", "101-200", "201-500", "501-1000", "1000+"]
binned = pd.cut(user_counts, bins=bins, labels=labels).value_counts().reindex(labels)
st.bar_chart(binned)
st.caption(f"Median ratings per user: {int(user_counts.median())}. Maximum: {int(user_counts.max())}.")

# 4. Age group activity
st.subheader("Ratings by age group")
age_order = ["Under 18", "18-24", "25-34", "35-44", "45-49", "50-55", "56+"]
age_counts = data["age_group"].value_counts().reindex(age_order).dropna()
st.bar_chart(age_counts)

# 5. Most rated movies
st.subheader("Top 10 most-rated movies")
top_movies = (
    data.groupby("clean_title")
    .agg(rating_count=("rating", "count"), avg_rating=("rating", "mean"))
    .sort_values("rating_count", ascending=False)
    .head(10)
    .round(2)
)
st.dataframe(top_movies, width="stretch")