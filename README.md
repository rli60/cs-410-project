# Movie Recommender System

This project lets users describe what they want to watch in plain language, such as "an action movie with a big plot twist" or "a funny family movie that is short." The React interface sends the query to a Python API and displays a ranked list of movie recommendations.

## Features

- Natural-language movie queries
- **BM25** and **TF-IDF** ranking methods
- Configurable recommendation count (up to 50 movies)
- Ranked results with the generated relevance score

## How Ranking Works

The cleaned MovieLens catalog is loaded once when the API starts. Each indexed movie includes its title, genres, year, and merged user tags.

- **BM25 with preference reranking:** Retrieves matches by term relevance using document frequency and document length, then reranks them using genre and tag preferences extracted from the query. Matching genres receive a larger bonus than matching tags, and the original BM25 score is normalized before reranking. This is the default method.
- **TF-IDF:** Scores matches using cosine similarity over TF-IDF vectors.


## Model Evaluation

We evaluated TF-IDF, BM25, and BM25 with preference reranking using 10 natural-language search queries and 297 labeled movie candidates. We compared the ranking methods using Precision@5, Recall@5, Precision@10, and Recall@10.

| Method | Precision@5 | Recall@5 | Precision@10 | Recall@10 |
|---|---|---|---|---|
| TF-IDF | 0.380 | 0.108 | 0.390 | 0.206 |
| BM25 | 0.780 | 0.222 | 0.740 | 0.416 |
| BM25 + Preferences | 0.920 | 0.271 | 0.900 | 0.533 |

BM25 with preference reranking performed best overall, improving Precision@10 from 0.74 to 0.90 compared to regular BM25.

To run the evaluation from the project root:

```
python evaluation/final_eval.py --evaluate
```

The evaluation results are saved in `evaluation/results/`, including overall scores, per-query results, and ranked movie recommendations.

## API

The backend is built with FastAPI and exposes the following endpoint:

### `POST /api/recommendations`

Request body:

```json
{
  "query": "An action movie with a big plot twist",
  "method": "bm25",
  "limit": 10
}
```

Example response:

```json
{
  "results": [
    {
      "movie_id": "123",
      "title": "Example Movie (2001)",
      "score": 1.25
    }
  ]
}
```

## Data

The project uses the [MovieLens dataset](https://grouplens.org/datasets/movielens/) with movie genres and user tags. `data/movies_cleaned.csv` is the prepared catalog used by the API. It contains movie IDs, titles, genres, years, tags, rating counts, and average ratings.

## Tech Stack

- **Frontend:** React 19 and Vite
- **Backend:** Python and FastAPI
- **Retrieval and ranking:** TF-IDF and BM25

## Getting Started

### Prerequisites

- Python 3.11 or newer
- Node.js and npm

Python dependencies used by the backend include FastAPI, Uvicorn, pandas, and Pydantic. If they are not already installed in your environment, install them from the project root:

```powershell
python -m pip install fastapi "uvicorn[standard]" pandas pydantic
```

### Start the Backend

From the project root, run:

```
python -m uvicorn backend.api:app --reload
```

The API will start at `http://localhost:8000`. The backend loads `data/movies_cleaned.csv` at startup.

### Start the Frontend

In a separate terminal:

```
cd frontend
npm install
npm run dev
```

Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The frontend proxies `/api` requests to `http://localhost:8000`.
