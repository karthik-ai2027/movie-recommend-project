# 🎬 CineMatch – Movie Recommendation System

Content-Based Filtering using TF-IDF + Cosine Similarity  
**AI/ML Project | Python · Flask · Scikit-learn**

---

## Project Structure

```
movie_recommender/
├── data/
│   ├── movies.csv               # Raw dataset (100 movies)
│   └── processed_movies.csv     # Generated after running pipeline
├── notebooks/
│   └── movie_recommender.ipynb  # Full ML pipeline notebook
├── templates/
│   └── index.html               # Flask HTML template (UI)
├── preprocess.py                # Data cleaning & feature engineering
├── recommender.py               # TF-IDF model + recommendation logic
├── app.py                       # Flask web application
├── requirements.txt             # Python dependencies
├── Project_Report.docx          # Full project report
└── README.md
```

---

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Run the Preprocessing (Optional — app auto-builds on first run)
```bash
python preprocess.py
```

### 3. Test the Recommendation Engine
```bash
python recommender.py
```

### 4. Launch the Web Application
```bash
python app.py
```
Open your browser at: **http://127.0.0.1:5000**

---

## How It Works

1. **Preprocessing**: Genres, keywords, and plot summaries are combined and cleaned (lowercased, stop words removed, suffix-stripped).
2. **TF-IDF Vectorisation**: Each movie is converted to a 3,122-dimensional feature vector using `TfidfVectorizer` with bigrams.
3. **Cosine Similarity**: A 99×99 matrix stores pairwise similarity between all movies.
4. **Recommendation**: For any input movie, the top-10 most similar movies are returned, ranked by similarity score.

---

## Running the Jupyter Notebook

```bash
jupyter notebook notebooks/movie_recommender.ipynb
```

The notebook covers the full pipeline with visualisations including a cosine similarity heatmap and genre/rating distributions.

---

## Sample Results

| Input           | Top Recommendations                      |
|-----------------|------------------------------------------|
| The Dark Knight | Se7en, The Godfather, Zodiac             |
| Spirited Away   | Princess Mononoke, Wall-E, Harry Potter  |
| The Godfather   | Goodfellas, Pulp Fiction, Zodiac         |
| Interstellar    | 2001 A Space Odyssey, Inception, Her     |
| La La Land      | Whiplash, Black Swan, Before Sunrise     |
