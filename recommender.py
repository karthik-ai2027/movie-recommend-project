"""
Step 3: Recommendation Logic Development
Content-Based Movie Recommendation using TF-IDF + Cosine Similarity
"""

import pandas as pd
import pickle
import os
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from preprocess import preprocess


# ─────────────────────────────────────────
# 1. Build TF-IDF Matrix & Similarity
# ─────────────────────────────────────────
def build_model(df):
    """Build TF-IDF vectorizer and cosine similarity matrix."""
    tfidf = TfidfVectorizer(
        max_features=5000,
        ngram_range=(1, 2),   # unigrams + bigrams
        sublinear_tf=True      # log-scale TF for better weighting
    )
    tfidf_matrix = tfidf.fit_transform(df["content"])
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)

    print(f"[INFO] TF-IDF matrix shape: {tfidf_matrix.shape}")
    print(f"[INFO] Cosine similarity matrix shape: {cosine_sim.shape}")
    return tfidf, tfidf_matrix, cosine_sim


# ─────────────────────────────────────────
# 2. Core Recommendation Function
# ─────────────────────────────────────────
def get_recommendations(movie_title, cosine_sim_matrix, movies_df, top_n=10):
    """
    Returns top_n recommended movies similar to movie_title.

    Parameters:
        movie_title       : str  - Title of the input movie
        cosine_sim_matrix : ndarray - NxN pairwise similarity matrix
        movies_df         : DataFrame - Processed movie data
        top_n             : int  - Number of recommendations to return

    Returns:
        list of dicts with title, genres, year, rating, similarity_score
    """
    # Normalise input for matching
    title_lower = movie_title.strip().lower()
    titles_lower = movies_df["title"].str.lower()

    # Exact match
    matches = titles_lower[titles_lower == title_lower]

    # Fallback: partial match
    if matches.empty:
        matches = titles_lower[titles_lower.str.contains(title_lower, na=False)]

    if matches.empty:
        return None, f"Movie '{movie_title}' not found in the dataset."

    idx = matches.index[0]
    matched_title = movies_df.loc[idx, "title"]

    # Get pairwise similarity scores for this movie
    sim_scores = list(enumerate(cosine_sim_matrix[idx]))

    # Sort by similarity (descending), skip self (index == idx)
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    sim_scores = [(i, s) for i, s in sim_scores if i != idx][:top_n]

    recommendations = []
    for i, score in sim_scores:
        row = movies_df.iloc[i]
        recommendations.append({
            "title":      row["title"],
            "genres":     row.get("genres", ""),
            "year":       int(row.get("year", 0)),
            "rating":     float(row.get("rating", 0)),
            "similarity": round(float(score), 4)
        })

    return recommendations, matched_title


# ─────────────────────────────────────────
# 3. Save / Load Model Artifacts
# ─────────────────────────────────────────
def save_model(df, cosine_sim, path="data/model.pkl"):
    """Persist the dataframe and similarity matrix to disk."""
    with open(path, "wb") as f:
        pickle.dump({"df": df, "cosine_sim": cosine_sim}, f)
    print(f"[SAVED] Model → {path}")


def load_model(path="data/model.pkl"):
    """Load persisted model."""
    with open(path, "rb") as f:
        data = pickle.load(f)
    return data["df"], data["cosine_sim"]


# ─────────────────────────────────────────
# 4. Build & Test
# ─────────────────────────────────────────
if __name__ == "__main__":
    # Build from scratch
    df = preprocess("data/movies.csv")
    tfidf, matrix, cosine_sim = build_model(df)
    save_model(df, cosine_sim)

    print("\n" + "="*60)
    print("RECOMMENDATION TESTS")
    print("="*60)

    test_movies = [
        "The Dark Knight",
        "Inception",
        "Spirited Away",
        "The Godfather",
        "NonExistentMovie XYZ"
    ]

    for movie in test_movies:
        recs, info = get_recommendations(movie, cosine_sim, df, top_n=5)
        print(f"\n📽  Input: '{movie}'")
        if recs is None:
            print(f"   ⚠  {info}")
        else:
            print(f"   Matched: '{info}'")
            print(f"   {'Title':<45} {'Genres':<30} {'Year':<6} {'Rating':<7} {'Score'}")
            print(f"   {'-'*100}")
            for r in recs:
                print(f"   {r['title']:<45} {r['genres']:<30} {r['year']:<6} {r['rating']:<7} {r['similarity']}")
