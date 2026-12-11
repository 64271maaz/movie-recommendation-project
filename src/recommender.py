from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

ROOT = Path(__file__).resolve().parent.parent
PROCESSED = ROOT / "data" / "processed"


class MovieRecommender:
    """Loads the cleaned data and builds the similarity matrices once."""

    def __init__(self):
        self.movies = pd.read_csv(PROCESSED / "movies_clean.csv")
        ratings = pd.read_csv(
            PROCESSED / "ratings_merged.csv",
            usecols=["user_id", "movie_id", "rating"],
        )

        # Movie stats for display
        stats = (
            ratings.groupby("movie_id")
            .agg(avg_rating=("rating", "mean"), rating_count=("rating", "count"))
            .reset_index()
        )
        self.movies = self.movies.merge(stats, on="movie_id", how="left")
        self.movies[["avg_rating", "rating_count"]] = self.movies[
            ["avg_rating", "rating_count"]
        ].fillna(0)

        # Position lookup: movie_id -> row number
        self.m_index = {m: i for i, m in enumerate(self.movies["movie_id"])}
        ratings = ratings[ratings["movie_id"].isin(self.m_index)]
        self.user_ids = np.sort(ratings["user_id"].unique())
        u_index = {u: i for i, u in enumerate(self.user_ids)}

        # User x movie matrix (0 = not rated)
        R = np.zeros((len(self.user_ids), len(self.movies)), dtype=np.float32)
        R[
            ratings["user_id"].map(u_index).values,
            ratings["movie_id"].map(self.m_index).values,
        ] = ratings["rating"].values
        mask = (R > 0).astype(np.float32)

        # Collaborative: mean-centered item-item cosine similarity
        global_mean = ratings["rating"].mean()
        user_cnt = mask.sum(axis=1)
        user_mean = np.where(user_cnt > 0, R.sum(axis=1) / np.maximum(user_cnt, 1), global_mean)
        Rc = (R - user_mean[:, None]) * mask
        self.item_sim = cosine_similarity(Rc.T).astype(np.float32)
        self.item_sim[self.item_sim < 0] = 0
        np.fill_diagonal(self.item_sim, 0)

        # Content-based: genre cosine similarity
        G = self.movies["genres"].str.get_dummies(sep="|").values.astype(np.float32)
        G_norm = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-9)
        self.content_sim = (G_norm @ G_norm.T).astype(np.float32)
        np.fill_diagonal(self.content_sim, 0)

    def _format(self, scores, idx, top_n, min_ratings):
        df = self.movies[["movie_id", "title", "genres", "avg_rating", "rating_count"]].copy()
        df["score"] = scores
        df = df.drop(index=idx)
        df = df[df["rating_count"] >= min_ratings]
        return df.sort_values(["score", "avg_rating"], ascending=False).head(top_n)

    def similar_content(self, movie_id, top_n=10, min_ratings=50):
        """Movies with the most similar genres."""
        idx = self.m_index[movie_id]
        return self._format(self.content_sim[idx], idx, top_n, min_ratings)

    def similar_collaborative(self, movie_id, top_n=10, min_ratings=50):
        """Movies that users tend to rate in a similar way."""
        idx = self.m_index[movie_id]
        return self._format(self.item_sim[idx], idx, top_n, min_ratings)