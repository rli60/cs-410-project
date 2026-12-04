import { useState } from 'react'
import './App.css'

const API_BASE_URL = (import.meta.env.VITE_API_BASE_URL ?? '/api').replace(/\/$/, '')

async function getRecommendations({ query, method, limit }) {
  const response = await fetch(`${API_BASE_URL}/recommendations`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ query, method, limit }),
  })

  if (!response.ok) {
    const details = await response.text()

    if (details) {
      throw new Error(`Request failed (${response.status}): ${details}`);
    } else {
      throw new Error(
        `Request failed (${response.status} ${response.statusText})`
      );
    }
  }

  const payload = await response.json()
  if (!payload || !Array.isArray(payload.results) || payload.results.some(
      (movie) =>
        !movie ||
        typeof movie.movie_id !== 'string' ||
        typeof movie.title !== 'string' ||
        typeof movie.score !== 'number',
    )
  ) {
    throw new Error('The recommendations API returned an invalid response.')
  }

  return payload.results
}

function App() {
  const [query, setQuery] = useState('')
  const [method, setMethod] = useState('bm25')
  const [limit, setLimit] = useState(10)
  const [results, setResults] = useState([])
  const [error, setError] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [hasSearched, setHasSearched] = useState(false)

  async function handleSubmit(event) {
    event.preventDefault()
    const trimmedQuery = query.trim()

    if (!trimmedQuery) {
      setError('Enter a description of the movie you want to find.')
      setResults([])
      setHasSearched(false)
      return
    }

    setIsLoading(true)
    setError('')
    setResults([])
    setHasSearched(true)

    // Fetch recommendations from the API
    try {
      const recommendations = await getRecommendations({ query: trimmedQuery, method, limit: Number(limit) })
      setResults(recommendations)
    } catch (requestError) {
      if (requestError instanceof Error) {
        setError(requestError.message);
      } else {
        setError('Unable to load recommendations.');
      }
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <main>
      <header>
        <h1>Movie Recommender System</h1>
      </header>
      <div className="description">
        <p>What would you like to watch? Describe what you feel like watching to get ranked movie suggestions.</p>
      </div>
      <form onSubmit={handleSubmit}>
        <div className="settings-row">
          <div className="setting">
            <label htmlFor="method">Ranking method</label>
            <select
              id="method"
              name="method"
              value={method}
              onChange={(event) => setMethod(event.target.value)}
            >
              <option value="bm25">BM25</option>
              <option value="tfidf">TF-IDF</option>
            </select>
          </div>

          <div className="setting">
            <label htmlFor="limit">Number of recommendations</label>
            <input
              id="limit"
              name="limit"
              type="number"
              min="1"
              max="40"
              value={limit}
              onChange={(event) => setLimit(event.target.value)}
              required
            />
          </div>
        </div>

        <div className="search-row">
          <div className="query-field">
            <textarea
              id="query"
              name="query"
              rows="3"
              value={query}
              onChange={(event) => setQuery(event.target.value)}
              placeholder="Try: An action movie with a big plot twist"
              required
            />
          </div>
        </div>
        <button type="submit" disabled={isLoading}>
            {isLoading ? 'Searching...' : 'Find movies'}
          </button>
      </form>

      {error && <p role="alert">{error}</p>}

      {hasSearched && (
        <section aria-labelledby="results-heading">
          <h2 id="results-heading">Your Recommendations</h2>
          {isLoading && <p>Loading recommendations...</p>}
          {!isLoading && results.length === 0 && <p>No matching movies found.</p>}
          {!isLoading && results.length > 0 && (
            <ol>
              {results.map((movie) => (
                <li key={movie.movie_id}>
                  <strong>{movie.title}</strong>
                  <span> (score: {movie.score.toFixed(3)})</span>
                </li>
              ))}
            </ol>
          )}
        </section>
      )}
    </main>
  )
}

export default App
