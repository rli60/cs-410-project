"""Run from the project root with python -m unittest -v test_recommendations."""
import unittest

from fastapi.testclient import TestClient

from backend.api import app


class RecommendationApiTests(unittest.TestCase):
    def test_both_methods_return_requested_number_of_distinct_movies(self):
        with TestClient(app) as client:
            for method in ("bm25", "tfidf"):
                with self.subTest(method=method):
                    response = client.post(
                        "/api/recommendations",
                        json={"query": "dark mystery", "method": method, "limit": 3},
                    )
                    self.assertEqual(response.status_code, 200, response.text)
                    results = response.json()["results"]
                    self.assertEqual(len(results), 3)
                    self.assertEqual(len({movie["movie_id"] for movie in results}), 3)
                    for movie in results:
                        self.assertTrue(movie["title"].strip())
                        self.assertIsInstance(movie["score"], (int, float))

    def test_limit_above_maximum_is_rejected(self):
        with TestClient(app) as client:
            response = client.post(
                "/api/recommendations", json={"query": "dark mystery", "limit": 51}
            )
            self.assertEqual(response.status_code, 422)
