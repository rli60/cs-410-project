import csv
import json
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root))

from backend.api import RecommendationRequest, index, recommendations

folder = root / "evaluation"
result_folder = folder / "results"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def get_rankings(query):
    request = RecommendationRequest(query=query, method="bm25", limit=10)
    final = recommendations(request)["results"]
    return {
        "TF-IDF": [m for m, _ in index.search_tfidf(query, 10)],
        "BM25": [m for m, _ in index.search_bm25(query, 10)],
        "BM25 + Preferences": [m["movie_id"] for m in final],
    }


def prepare(queries):
    path = folder / "final_labels.csv"
    if path.exists():
        print("final_labels.csv already exists. It was not overwritten.")
        return

    old = read_csv(folder / "relevance_labels.csv")
    labels = {(int(r["query_number"]), r["movie_id"]): r["relevant"] for r in old}
    movies = {r["movieId"]: r for r in read_csv(root / "data" / "movies_cleaned.csv")}
    rows = []

    for i, item in enumerate(queries, 1):
        query = item["q"]
        ids = []
        for ranked in get_rankings(query).values():
            for movie_id in ranked:
                if movie_id not in ids:
                    ids.append(movie_id)
        for j, movie_id in labels:
            if j == i and movie_id not in ids:
                ids.append(movie_id)

        for movie_id in ids:
            movie = movies.get(movie_id, {})
            text = (movie.get("genres", "") + " " + movie.get("tag", ""))[:300]
            rows.append({
                "query_number": i,
                "query": query,
                "movie_id": movie_id,
                "title": index.titles.get(movie_id, ""),
                "movie_text": text,
                "relevant": labels.get((i, movie_id), ""),
            })

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    missing = sum(r["relevant"] == "" for r in rows)
    print("Saved:", path)
    print("Total candidate rows:", len(rows))
    print("New movies to label:", missing)
    print("Fill each empty relevant cell with 1 or 0 before evaluating.")


def save_csv(path, rows, fields):
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def evaluate(queries):
    rows = read_csv(folder / "final_labels.csv")
    missing = [r for r in rows if r["relevant"] not in ("0", "1")]
    if missing:
        print("Still missing", len(missing), "relevance labels in final_labels.csv.")
        return

    labels = {(int(r["query_number"]), r["movie_id"]): int(r["relevant"]) for r in rows}
    per_query = []
    ranked_rows = []
    methods = ("TF-IDF", "BM25", "BM25 + Preferences")

    for i, item in enumerate(queries, 1):
        query = item["q"]
        relevant = {m for (j, m), value in labels.items() if j == i and value == 1}
        for method, ranked in get_rankings(query).items():
            scores = {"query_number": i, "query": query, "method": method}
            for k in (5, 10):
                hits = sum(m in relevant for m in ranked[:k])
                scores[f"P@{k}"] = hits / k
                scores[f"R@{k}"] = hits / len(relevant) if relevant else 0
            per_query.append(scores)
            for rank, movie_id in enumerate(ranked, 1):
                if (i, movie_id) not in labels:
                    raise ValueError("Missing movie from final_labels.csv: " + movie_id)
                ranked_rows.append({
                    "query_number": i,
                    "query": query,
                    "method": method,
                    "rank": rank,
                    "movie_id": movie_id,
                    "title": index.titles[movie_id],
                    "relevant": labels[(i, movie_id)],
                })

    metrics = ("P@5", "R@5", "P@10", "R@10")
    summary = []
    for method in methods:
        found = [r for r in per_query if r["method"] == method]
        result = {"method": method}
        for key in metrics:
            result[key] = round(sum(r[key] for r in found) / len(found), 3)
        summary.append(result)
        print(method, " ".join(f"{key}={result[key]:.3f}" for key in metrics))

    result_folder.mkdir(exist_ok=True)
    for r in per_query:
        for key in metrics:
            r[key] = round(r[key], 3)

    save_csv(result_folder / "final_per_query.csv", per_query,
             ["query_number", "query", "method", *metrics])
    save_csv(result_folder / "final_summary.csv", summary, ["method", *metrics])
    save_csv(result_folder / "final_ranked_movies.csv", ranked_rows,
             ["query_number", "query", "method", "rank", "movie_id", "title", "relevant"])
    print("Saved final results in evaluation/results/")
    print("Recall is measured against the relevant movies in the judged candidate pool.")


with open(folder / "pooled_queries.json", encoding="utf-8") as f:
    queries = json.load(f)["queries"]

if len(sys.argv) != 2 or sys.argv[1] not in ("--prepare", "--evaluate"):
    print("Usage: python evaluation/final_eval.py --prepare | --evaluate")
elif sys.argv[1] == "--prepare":
    prepare(queries)
else:
    evaluate(queries)
