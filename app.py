"""
Step 4: Flask Web Application
Movie Recommendation System
Run: python app.py
Then open: http://127.0.0.1:5000
"""

import os
import json
from flask import Flask, render_template, request, jsonify
from recommender import build_model, get_recommendations, save_model, load_model
from preprocess import preprocess

app = Flask(__name__)

# ─────────────────────────────────────────
# Load or build model on startup
# ─────────────────────────────────────────
MODEL_PATH = "data/model.pkl"

if os.path.exists(MODEL_PATH):
    print("[INFO] Loading saved model...")
    movies_df, cosine_sim = load_model(MODEL_PATH)
else:
    print("[INFO] Building model from scratch...")
    movies_df, cosine_sim = None, None
    df = preprocess("data/movies.csv")
    _, _, cosine_sim = build_model(df)
    movies_df = df
    save_model(df, cosine_sim)

print(f"[READY] {len(movies_df)} movies loaded. Server starting...")


# ─────────────────────────────────────────
# Routes
# ─────────────────────────────────────────
@app.route("/")
def index():
    """Serve the main page."""
    # Pass all movie titles for the autocomplete
    titles = sorted(movies_df["title"].tolist())
    return render_template("index.html", titles=json.dumps(titles))


@app.route("/recommend", methods=["POST"])
def recommend():
    """API endpoint: returns JSON list of recommendations."""
    data = request.get_json()
    movie_title = data.get("title", "").strip()

    if not movie_title:
        return jsonify({"error": "Please enter a movie title."}), 400

    recs, info = get_recommendations(movie_title, cosine_sim, movies_df, top_n=10)

    if recs is None:
        return jsonify({"error": info}), 404

    return jsonify({
        "matched_title": info,
        "recommendations": recs
    })


@app.route("/movies")
def movies():
    """Return all movie titles (for search suggestions)."""
    titles = sorted(movies_df["title"].tolist())
    return jsonify(titles)


# ─────────────────────────────────────────
# Run
# ─────────────────────────────────────────
if __name__ == "__main__":
    app.run(debug=True, port=5000)
