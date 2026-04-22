import sys, os
sys.path.insert(0, os.path.dirname(__file__))

from flask import Flask, render_template, jsonify, request, send_from_directory
from models.recommender import MusicRecommender

app = Flask(__name__)
rec = MusicRecommender()

# ─── Pages ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    return render_template("index.html")

# ─── API ─────────────────────────────────────────────────────────────────────

@app.route("/api/stats")
def api_stats():
    return jsonify(rec.get_stats())

@app.route("/api/songs")
def api_songs():
    page     = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 20))
    genre    = request.args.get("genre", None)
    sort     = request.args.get("sort", "popularity")
    songs, total = rec.get_all_songs(page, per_page, genre, sort)
    return jsonify({"songs": songs, "total": total, "page": page, "per_page": per_page})

@app.route("/api/songs/<song_id>")
def api_song(song_id):
    song = rec.get_song(song_id)
    if not song:
        return jsonify({"error": "Not found"}), 404
    similar = rec.recommend_similar(song_id, 6)
    return jsonify({"song": song, "similar": similar})

@app.route("/api/recommend/user/<user_id>")
def api_recommend_user(user_id):
    n = int(request.args.get("n", 12))
    songs = rec.recommend_for_user(user_id, n)
    return jsonify({"recommendations": songs, "user_id": user_id})

@app.route("/api/recommend/similar/<song_id>")
def api_recommend_similar(song_id):
    n = int(request.args.get("n", 8))
    songs = rec.recommend_similar(song_id, n)
    return jsonify({"recommendations": songs})

@app.route("/api/recommend/genre/<genre>")
def api_recommend_genre(genre):
    n = int(request.args.get("n", 12))
    songs = rec.recommend_by_genre(genre, n)
    return jsonify({"recommendations": songs})

@app.route("/api/recommend/mood/<mood>")
def api_recommend_mood(mood):
    n = int(request.args.get("n", 12))
    songs = rec.recommend_by_mood(mood, n)
    return jsonify({"recommendations": songs})

@app.route("/api/search")
def api_search():
    q = request.args.get("q", "")
    results = rec.search(q, 20)
    return jsonify({"results": results, "query": q})

@app.route("/api/genres")
def api_genres():
    return jsonify(rec.get_genres())

@app.route("/api/moods")
def api_moods():
    return jsonify(rec.get_moods())

@app.route("/api/users/sample")
def api_sample_users():
    return jsonify(rec.get_sample_users(12))

@app.route("/api/users/<user_id>/history")
def api_user_history(user_id):
    history = rec.get_user_history(user_id)
    return jsonify({"history": history, "user_id": user_id})

@app.route("/api/trending")
def api_trending():
    songs = rec._popular_songs(12)
    return jsonify({"songs": songs})

if __name__ == "__main__":
    print("\n🎵  Music Recommendation System starting…")
    print("🌐  Open http://127.0.0.1:5000  in your browser\n")
    app.run(debug=True, port=5000)
