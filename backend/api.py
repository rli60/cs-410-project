from pathlib import Path
from typing import Literal
from fastapi import FastAPI
from pydantic import BaseModel, Field
from backend.ranking import Index, load_cleaned

app = FastAPI(title="Movie Recommender API")

# Load and index the catalog once rather than rebuilding it for every request
data_path = Path(__file__).resolve().parents[1] / "data" / "movies_cleaned.csv"
index = Index(load_cleaned(data_path))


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


@app.post("/api/recommendations", response_model=RecommendationResponse)
def recommendations(request: RecommendationRequest):
    query = request.query.strip()
    if not query:
        return {"results": []}
    
    if request.method == "bm25":
        search = index.search_bm25
    else:
        search = index.search_tfidf

    hits = search(query, request.limit)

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