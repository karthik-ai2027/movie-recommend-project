"""
Step 2: Data Preprocessing & Feature Engineering
Movie Recommendation System
"""

import pandas as pd
import re
import os

# ─────────────────────────────────────────
# 1. Load Dataset
# ─────────────────────────────────────────
def load_data(path="data/movies.csv"):
    df = pd.read_csv(path, on_bad_lines='skip')
    print(f"[INFO] Loaded {len(df)} movies.")
    print(f"[INFO] Columns: {list(df.columns)}")
    return df


# ─────────────────────────────────────────
# 2. Handle Missing Values
# ─────────────────────────────────────────
def handle_missing(df):
    text_cols = ["genres", "keywords", "plot_summary"]
    for col in text_cols:
        if col in df.columns:
            df[col] = df[col].fillna("")
    print("[INFO] Missing values handled.")
    return df


# ─────────────────────────────────────────
# 3. Text Cleaning (without NLTK/SpaCy)
# ─────────────────────────────────────────
STOP_WORDS = {
    "a","an","the","and","or","but","in","on","at","to","for","of","with",
    "his","her","its","their","our","is","are","was","were","be","been",
    "has","have","had","do","does","did","will","would","could","should",
    "from","by","as","this","that","these","those","it","he","she","they",
    "we","you","i","me","him","us","them","my","your","into","after",
    "during","while","when","where","who","which","what","how","all","not",
    "more","also","than","then","so","up","out","about","over","just"
}

def clean_text(text):
    """Lowercase, remove punctuation, remove stop words, basic stemming."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    tokens = [t for t in tokens if t not in STOP_WORDS and len(t) > 2]
    # Simple suffix-stripping stemmer
    stemmed = []
    for t in tokens:
        if t.endswith("ing"):
            t = t[:-3]
        elif t.endswith("tion"):
            t = t[:-4]
        elif t.endswith("ness"):
            t = t[:-4]
        elif t.endswith("ies"):
            t = t[:-3] + "y"
        elif t.endswith("ed") and len(t) > 4:
            t = t[:-2]
        stemmed.append(t)
    return " ".join(stemmed)


# ─────────────────────────────────────────
# 4. Combine Features into a Single String
# ─────────────────────────────────────────
def combine_features(row):
    parts = []
    # Weight genres more by repeating them
    if "genres" in row and row["genres"]:
        parts.append(row["genres"] + " " + row["genres"])
    if "keywords" in row and row["keywords"]:
        parts.append(row["keywords"] + " " + row["keywords"])
    if "plot_summary" in row and row["plot_summary"]:
        parts.append(row["plot_summary"])
    return " ".join(parts)


# ─────────────────────────────────────────
# 5. Full Preprocessing Pipeline
# ─────────────────────────────────────────
def preprocess(path="data/movies.csv"):
    df = load_data(path)
    df = handle_missing(df)

    # Combine raw text features
    df["raw_content"] = df.apply(combine_features, axis=1)

    # Clean combined text
    df["content"] = df["raw_content"].apply(clean_text)

    # Drop duplicates by title
    df.drop_duplicates(subset="title", inplace=True)
    df.reset_index(drop=True, inplace=True)

    print(f"[INFO] After dedup: {len(df)} movies.")
    print("[INFO] Sample content vector:")
    print(df[["title", "content"]].head(3).to_string(index=False))

    return df


# ─────────────────────────────────────────
# Run standalone
# ─────────────────────────────────────────
if __name__ == "__main__":
    df = preprocess()
    out = "data/processed_movies.csv"
    df.to_csv(out, index=False)
    print(f"\n[SAVED] Processed dataset → {out}")
    print(f"Shape: {df.shape}")
    print(df[["title", "genres", "year", "rating"]].head(10).to_string(index=False))
