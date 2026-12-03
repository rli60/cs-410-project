import pandas as pd

movies_cleaned = pd.read_csv("movies_cleaned.csv")
movies_cleaned["tag"] = movies_cleaned["tag"].fillna("")

#takes in mood word dictionary for the query in the form (matched genres, matched tags)
def re_rank_prefs(bm25_rankings, prefs, movies_cleaned):

    if not bm25_rankings:
        return []

    #if no preferences were matched return original rankings
    if not prefs:
        return bm25_rankings

    #get highest score and normalize
    top_score = bm25_rankings[0][1] or 1.0

    #make a set of pref genres
    pref_genres = {i.lower() for i in prefs["genres"]}

    #make a set of pref tags
    pref_tags = {j.lower() for j in prefs["tags"]}

    #make a dictionary mapping each movie id to its genres and tags
    movies = {}
    for movieId, genres, tags in zip(movies_cleaned["movieId"], movies_cleaned["genres"], movies_cleaned["tag"]):
        movies[movieId] = ({i.lower() for i in genres.split('|')}, tags.lower())

    #create constants for reranking based on genres and tags matched (can change after testing)
    t = 0.05
    g = 0.1

    re_ranked = []

    #loop over bm25 rankings and get each movie's score, re rank based on how well prefs match actual movies tags and genres
    for movie_id, score in bm25_rankings:
        movie = movies.get(movie_id, (set(), ''))
        movie_genres = movie[0]
        movie_tags = movie[1]

        genres_count = len(pref_genres & movie_genres)

        tags_count = 0
        
        for i in pref_tags:
            if i in movie_tags:
                tags_count += 1

        s = (score / top_score) + genres_count * g + tags_count * t

        re_ranked.append((movie_id, s))

    #re rank the new list based on highest score to lowest score
    re_ranked.sort(key=lambda x: x[1], reverse=True)
    return re_ranked

#test to check if this works
test_rankings = [(6, 24.0), (3, 21.0), (1, 18.0), (2, 6.0)]
test_prefs = {"genres": ["Comedy", "Romance"], "tags": ["feel-good"]}

print(re_rank_prefs(test_rankings, test_prefs, movies_cleaned))




    


