# 🎵 SoundWave — Music Recommendation System

A full-stack professional music recommendation system built with Python (Flask) + a stunning dark-themed web UI, powered by **Collaborative Filtering (SVD)**.

---

## 🚀 Quick Start

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Generate the dataset (only once)
python data/generate_dataset.py

# 3. Start the server
python app.py

# 4. Open in your browser
# http://127.0.0.1:5000
```

---

## 📁 Project Structure

```
music_recommender/
├── app.py                      # Flask application & API routes
├── requirements.txt
├── data/
│   ├── generate_dataset.py     # Generates songs.csv & user_listens.csv
│   ├── songs.csv               # 90+ songs with full Spotify-style audio features
│   └── user_listens.csv        # 8,000+ play events across 300 simulated users
├── models/
│   ├── recommender.py          # SVD collaborative filtering engine
│   └── cf_model.pkl            # Auto-generated trained model cache
└── templates/
    └── index.html              # Full UI (sidebar + player + pages)
```

---

## 🎯 Features

| Feature | Description |
|---|---|
| **Collaborative Filtering** | SVD matrix factorization on user–song rating matrix |
| **Content-Based Similarity** | Cosine similarity on 10 audio features for "More Like This" |
| **Music Player** | Full player bar: play/pause, next, prev, seek, volume, shuffle, repeat |
| **Personalized Recs** | Select a user → get AI-powered song recommendations |
| **Genre Explorer** | Browse songs by genre with one click |
| **Mood Filter** | Filter songs by mood (Happy, Sad, Energetic, etc.) |
| **Search** | Real-time search across titles, artists & genres |
| **Full Library** | Paginated library with sort & filter controls |
| **Trending** | Popularity-ranked song list |
| **Like / Favorite** | Mark songs as liked within the session |
| **Toast Notifications** | Non-intrusive feedback for all actions |

---

## 🧠 Recommendation Engine

### Collaborative Filtering (SVD)
- Builds a **User × Song rating matrix** from `user_listens.csv`
- Applies **Singular Value Decomposition** (`scipy.sparse.linalg.svds`) with k=50 latent factors
- For any selected user, predicts ratings for unlistened songs and returns top-N

### Content-Based Similarity
- Uses 10 Spotify-style audio features: `energy`, `valence`, `danceability`, `acousticness`, `instrumentalness`, `tempo`, `loudness`, `speechiness`, `liveness`, `popularity`
- Normalized with MinMaxScaler
- Cosine similarity matrix for instant "Similar Songs" lookup

### Fallback
- Cold-start users → falls back to popularity-ranked songs

---

## 🌐 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/api/stats` | System statistics |
| GET | `/api/songs` | Paginated song library |
| GET | `/api/songs/<id>` | Song detail + similar tracks |
| GET | `/api/recommend/user/<id>` | Personalized CF recommendations |
| GET | `/api/recommend/similar/<id>` | Content-based similar songs |
| GET | `/api/recommend/genre/<genre>` | Genre-based recommendations |
| GET | `/api/recommend/mood/<mood>` | Mood-based recommendations |
| GET | `/api/search?q=<query>` | Full-text song search |
| GET | `/api/genres` | All available genres |
| GET | `/api/moods` | All available moods |
| GET | `/api/users/sample` | Sample user IDs |
| GET | `/api/trending` | Top trending songs |

---

## 🎨 UI Pages

- **Home** — Hero banner + Trending grid + Personalized picks
- **Trending** — Full sortable list with popularity bars
- **For You** — AI-recommended songs for selected user
- **Library** — Complete catalog with genre filter & sorting
- **Genre pages** — Click any genre in sidebar
- **Mood pages** — Click any mood chip in sidebar
- **Search** — Real-time results as you type

---

## 📊 Dataset

The included dataset simulates Spotify-style data:

**songs.csv columns:**
`song_id, title, artist, genre, year, mood, energy, valence, danceability, acousticness, instrumentalness, tempo, loudness, speechiness, liveness, duration_ms, popularity, key, mode, time_signature, album, image_url`

**user_listens.csv columns:**
`user_id, song_id, play_count, rating, liked`

---

## 🔧 Extending the Project

1. **Real dataset**: Replace `songs.csv` and `user_listens.csv` with the actual [Spotify Million Song Dataset](https://www.kaggle.com/datasets/notshrirang/spotify-million-song-dataset)
2. **Real audio**: Add MP3 files to `static/audio/` and update `song.audio_url` in songs.csv
3. **User accounts**: Add Flask-Login for persistent user sessions
4. **Database**: Swap CSV files for SQLite/PostgreSQL with SQLAlchemy
5. **More models**: Add ALS, NMF, or neural collaborative filtering
