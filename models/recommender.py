import os
import pickle
import warnings
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import MinMaxScaler

warnings.filterwarnings("ignore")

DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "cf_model.pkl")

AUDIO_FEATURES = [
    "energy", "valence", "danceability", "acousticness",
    "instrumentalness", "tempo", "loudness", "speechiness",
    "liveness", "popularity",
]


class MusicRecommender:
    def __init__(self):
        self.songs_df   = None
        self.listens_df = None
        self.user_item  = None   # dense rating matrix  [users × songs]
        self.U = self.sigma = self.Vt = None  # SVD factors
        self.song_id_to_idx  = {}
        self.user_id_to_idx  = {}
        self.idx_to_song_id  = {}
        self.content_sim     = None  # content-based similarity matrix
        self._load_data()
        self._load_or_train()

    # ── Data ─────────────────────────────────────────────────────────────────
    def _load_data(self):
        self.songs_df   = pd.read_csv(os.path.join(DATA_DIR, "songs.csv"))
        self.listens_df = pd.read_csv(os.path.join(DATA_DIR, "user_listens.csv"))

        # Build index mappings
        song_ids = self.songs_df["song_id"].tolist()
        user_ids = self.listens_df["user_id"].unique().tolist()
        self.song_id_to_idx = {s: i for i, s in enumerate(song_ids)}
        self.user_id_to_idx = {u: i for i, u in enumerate(user_ids)}
        self.idx_to_song_id = {i: s for s, i in self.song_id_to_idx.items()}

    # ── Training ──────────────────────────────────────────────────────────────
    def _load_or_train(self):
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, "rb") as f:
                saved = pickle.load(f)
            self.U, self.sigma, self.Vt = saved["U"], saved["sigma"], saved["Vt"]
            self.user_item = saved["user_item"]
            self.content_sim = saved["content_sim"]
        else:
            self._train()

    def _train(self):
        n_users = len(self.user_id_to_idx)
        n_songs = len(self.song_id_to_idx)

        # Build user-item rating matrix
        mat = np.zeros((n_users, n_songs))
        for _, row in self.listens_df.iterrows():
            u = self.user_id_to_idx.get(row["user_id"])
            s = self.song_id_to_idx.get(row["song_id"])
            if u is not None and s is not None:
                mat[u, s] = row["rating"]

        self.user_item = mat

        # Normalize (subtract row mean)
        row_means = np.true_divide(mat.sum(1), (mat != 0).sum(1) + 1e-9)
        mat_norm  = mat.copy()
        for i in range(n_users):
            mask = mat[i] != 0
            mat_norm[i][mask] -= row_means[i]

        sparse = csr_matrix(mat_norm)
        k = min(50, n_users - 1, n_songs - 1)
        U, sigma, Vt = svds(sparse, k=k)
        # Sort by descending singular value
        idx = np.argsort(sigma)[::-1]
        self.U, self.sigma, self.Vt = U[:, idx], sigma[idx], Vt[idx, :]

        # Content-based similarity on audio features
        feats = self.songs_df[AUDIO_FEATURES].values
        scaler = MinMaxScaler()
        feats_scaled = scaler.fit_transform(feats)
        self.content_sim = cosine_similarity(feats_scaled)

        with open(MODEL_PATH, "wb") as f:
            pickle.dump({
                "U": self.U, "sigma": self.sigma, "Vt": self.Vt,
                "user_item": self.user_item, "content_sim": self.content_sim,
            }, f)

    # ── Recommendation ────────────────────────────────────────────────────────
    def recommend_for_user(self, user_id: str, n: int = 10):
        """SVD-based collaborative filtering for an existing user."""
        u_idx = self.user_id_to_idx.get(user_id)
        if u_idx is None:
            return self._popular_songs(n)

        predicted = self.U[u_idx] @ np.diag(self.sigma) @ self.Vt
        listened  = set(np.where(self.user_item[u_idx] > 0)[0])
        scores = [(i, predicted[i]) for i in range(len(predicted)) if i not in listened]
        scores.sort(key=lambda x: x[1], reverse=True)

        song_ids = [self.idx_to_song_id[i] for i, _ in scores[:n]]
        return self._enrich(song_ids)

    def recommend_similar(self, song_id: str, n: int = 10):
        """Content-based: find songs most similar to a given song."""
        s_idx = self.song_id_to_idx.get(song_id)
        if s_idx is None:
            return self._popular_songs(n)

        sim_scores = list(enumerate(self.content_sim[s_idx]))
        sim_scores.sort(key=lambda x: x[1], reverse=True)
        similar_ids = [self.idx_to_song_id[i] for i, _ in sim_scores[1: n + 1]]
        return self._enrich(similar_ids)

    def recommend_by_genre(self, genre: str, n: int = 10):
        subset = self.songs_df[self.songs_df["genre"].str.lower() == genre.lower()]
        return subset.sort_values("popularity", ascending=False).head(n).to_dict("records")

    def recommend_by_mood(self, mood: str, n: int = 10):
        subset = self.songs_df[self.songs_df["mood"].str.lower() == mood.lower()]
        return subset.sort_values("popularity", ascending=False).head(n).to_dict("records")

    def search(self, query: str, n: int = 20):
        q = query.lower()
        mask = (
            self.songs_df["title"].str.lower().str.contains(q, na=False) |
            self.songs_df["artist"].str.lower().str.contains(q, na=False) |
            self.songs_df["genre"].str.lower().str.contains(q, na=False)
        )
        return self.songs_df[mask].head(n).to_dict("records")

    def get_song(self, song_id: str):
        row = self.songs_df[self.songs_df["song_id"] == song_id]
        return row.iloc[0].to_dict() if len(row) else None

    def get_all_songs(self, page: int = 1, per_page: int = 20, genre: str = None, sort: str = "popularity"):
        df = self.songs_df.copy()
        if genre and genre != "All":
            df = df[df["genre"] == genre]
        if sort in df.columns:
            df = df.sort_values(sort, ascending=(sort == "title"))
        total = len(df)
        start = (page - 1) * per_page
        songs = df.iloc[start: start + per_page].to_dict("records")
        return songs, total

    def get_genres(self):
        return sorted(self.songs_df["genre"].unique().tolist())

    def get_moods(self):
        return sorted(self.songs_df["mood"].unique().tolist())

    def get_stats(self):
        return {
            "total_songs":  len(self.songs_df),
            "total_users":  len(self.user_id_to_idx),
            "total_listens": len(self.listens_df),
            "genres":       len(self.songs_df["genre"].unique()),
        }

    def _popular_songs(self, n: int):
        return self.songs_df.sort_values("popularity", ascending=False).head(n).to_dict("records")

    def _enrich(self, song_ids):
        rows = []
        for sid in song_ids:
            row = self.songs_df[self.songs_df["song_id"] == sid]
            if len(row):
                rows.append(row.iloc[0].to_dict())
        return rows

    def get_user_history(self, user_id: str):
        df = self.listens_df[self.listens_df["user_id"] == user_id]
        df = df.merge(self.songs_df, on="song_id").sort_values("play_count", ascending=False)
        return df.head(20).to_dict("records")

    def get_sample_users(self, n: int = 10):
        return list(self.user_id_to_idx.keys())[:n]
