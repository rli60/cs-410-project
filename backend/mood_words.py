"""Mood word mapping: query -> {"genres": [...], "tags": [...]} (format used by re_rank_prefs)."""
import re

# mood word(s) -> MovieLens genres + user-tag keywords (tags are matched as substrings)
_GROUPS = [
    (["funny", "hilarious", "humorous", "comedic", "laugh", "lighthearted"],
     ["comedy"], ["funny", "hilarious", "humor"]),
    (["family", "kids", "kid", "children", "childhood"],
     ["children"], ["family", "kids", "childhood"]),
    (["animated", "cartoon"], ["animation"], ["animation", "cartoon"]),
    (["dark", "gritty", "grim", "noir"],
     ["thriller", "crime"], ["dark", "gritty", "noir"]),
    (["scary", "spooky", "creepy", "haunted", "terrifying", "horror"],
     ["horror"], ["scary", "creepy", "haunted"]),
    (["twist", "twisty", "mind bending", "surprise ending"],
     ["mystery", "thriller"], ["twist", "mind-bending"]),
    (["romantic", "romance", "love"], ["romance"], ["romantic", "love"]),
    (["feel good", "feelgood", "heartwarming", "uplifting", "wholesome"],
     ["comedy"], ["feel-good", "heartwarming", "uplifting"]),
    (["sad", "emotional", "tearjerker", "touching"],
     ["drama"], ["sad", "emotional", "tearjerker"]),
    (["suspenseful", "suspense", "thrilling", "intense", "tense"],
     ["thriller"], ["suspense", "intense", "tense"]),
    (["action", "explosive", "fast paced"], ["action"], ["action"]),
    (["adventure"], ["adventure"], ["adventure"]),
    (["sci fi", "scifi", "space", "futuristic", "alien", "aliens"],
     ["sci-fi"], ["sci-fi", "space", "futuristic", "aliens"]),
    (["fantasy", "magical", "magic"], ["fantasy"], ["fantasy", "magic"]),
    (["mystery", "detective", "whodunit"], ["mystery", "crime"], ["mystery", "detective"]),
    (["crime", "heist", "gangster"], ["crime"], ["crime", "heist", "gangster"]),
    (["war"], ["war"], ["war"]),
    (["western", "cowboy"], ["western"], ["western"]),
    (["musical"], ["musical"], ["musical"]),
    (["documentary"], ["documentary"], ["documentary"]),
    (["quirky", "weird", "offbeat", "surreal"], [], ["quirky", "weird", "offbeat", "surreal"]),
    (["smart", "clever", "cerebral", "thought provoking"], [], ["thought-provoking", "clever", "cerebral"]),
]

MOOD_MAP = {w: (g, t) for words, g, t in _GROUPS for w in words}


def map_mood_words(query):
    """Return {"genres": [...], "tags": [...]} for every mood word found in the query."""
    q = " " + re.sub(r"[^a-z0-9]+", " ", query.lower()) + " "   # 'feel-good' -> 'feel good'
    genres, tags = set(), set()
    for word, (g, t) in MOOD_MAP.items():
        if f" {word} " in q:
            genres.update(g)
            tags.update(t)
    return {"genres": sorted(genres), "tags": sorted(tags)}


if __name__ == "__main__":
    for q in ["a funny family movie that is short", "dark mystery with a plot twist",
              "feel-good romantic comedy", "scary haunted house", "an action movie with a big plot twist"]:
        print(q, "->", map_mood_words(q))