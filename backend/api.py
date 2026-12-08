import contextlib
import importlib
import io
import os
import re
from pathlib import Path
from typing import Literal

from fastapi import FastAPI
from pydantic import BaseModel, Field

from backend.ranking import Index, load_cleaned
from backend.ranking import STOP
from backend.mood_words import map_mood_words

app = FastAPI(title="Movie Recommender API")

# Load and index the catalog once rather than rebuilding it for every request
data_path = Path(__file__).resolve().parents[1] / "data" / "movies_cleaned.csv"
index = Index(load_cleaned(data_path))

# Temporarily change the working directory to import the preference module,
# suppress its printed output, and restore the original directory afterward
original_cwd = Path.cwd()
try:
    os.chdir(data_path.parent)
    with contextlib.redirect_stdout(io.StringIO()):
        preference_module = importlib.import_module("backend.re_rank_prefs")
finally:
    os.chdir(original_cwd)

preference_movies = preference_module.movies_cleaned.copy()
preference_movies["movieId"] = preference_movies["movieId"].astype(str)
preference_movies["genres"] = preference_movies["genres"].fillna("").astype(str)
preference_movies["tag"] = preference_movies["tag"].fillna("").astype(str)

genre_vocabulary = set()

for genres in preference_movies["genres"]:
    for genre in genres.split("|"):
        cleaned_genre = genre.strip().lower()

        if cleaned_genre and cleaned_genre != "(no genres listed)":
            genre_vocabulary.add(cleaned_genre)

tag_vocabulary = set()

for tags in preference_movies["tag"]:
    words = re.findall(r"[a-z0-9]+", tags.lower())

    for word in words:
        tag_vocabulary.add(word)


class RecommendationRequest(BaseModel):
    query: str = Field(min_length=1, max_length=500)
    method: Literal["bm25", "tfidf"] = "bm25"
    limit: int = Field(default=10, ge=1, le=50)


class MovieResult(BaseModel):
    movie_id: str
    title: str
    score: float


class RecommendationResponse(BaseModel):
    results: list[MovieResult]


def extract_query_preferences(query: str) -> dict[str, list[str]]:
    all_query_words = set(re.findall(r"[a-z0-9]+", query.lower()))
    preference_words = all_query_words - STOP

    genres = []
    for genre in genre_vocabulary:
        words = set(re.findall(r"[a-z0-9]+", genre))

        if words <= all_query_words:
            genres.append(genre)

    tags = sorted(preference_words & tag_vocabulary)
    mood = map_mood_words(query)
    return {"genres": sorted(set(genres) | set(mood["genres"])),
            "tags": sorted(set(tags) | set(mood["tags"]))}


@app.post("/api/recommendations", response_model=RecommendationResponse)
def recommendations(request: RecommendationRequest):
    query = request.query.strip()
    if not query:
        return {"results": []}

    if request.method == "bm25":
        # Retrieve a wider BM25 set so preference matches can affect the final order.
        hits = index.search_bm25(query, max(request.limit, 100))
        preferences = extract_query_preferences(query)
        hits = preference_module.re_rank_prefs(
            hits, preferences, preference_movies
        )
    else:
        hits = index.search_tfidf(query, request.limit)

    hits = hits[: request.limit]

    results = []

    for movie_id, score in hits:
        results.append({
            "movie_id": str(movie_id),
            "title": index.titles[movie_id],
            "score": float(score),
        })

    return {
        "results": results
    }