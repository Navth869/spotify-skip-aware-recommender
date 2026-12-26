"""Load the Spotify tracks catalogue and build one feature vector per song.

Feature blocks (each L2-normalised, then weighted and concatenated):
  type     - genre one-hot (a track can carry several genres)
  language - from the genre tag; title script only when no tag gives a language
  feeling  - from mood-type genre tags (sad, party, sleep...), else from
             rhythm (energy, danceability, tempo) and valence
  sound    - standardised Spotify audio features
"""
import os
import re
import urllib.request

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.preprocessing import StandardScaler, normalize

URL = "https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset/resolve/main/dataset.csv"
PATH = os.path.join(os.path.dirname(__file__), "data", "dataset.csv")

AUDIO = ["danceability", "energy", "loudness", "speechiness", "acousticness",
         "instrumentalness", "liveness", "valence", "tempo"]

WEIGHTS = {"type": 1.0, "language": 1.0, "feeling": 0.7, "sound": 1.0}

GENRE_LANGUAGE = {
    "cantopop": "cantonese", "mandopop": "mandarin",
    "j-pop": "japanese", "j-rock": "japanese", "j-idol": "japanese",
    "j-dance": "japanese", "anime": "japanese", "k-pop": "korean",
    "spanish": "spanish", "latin": "spanish", "latino": "spanish",
    "reggaeton": "spanish", "salsa": "spanish", "tango": "spanish",
    "brazil": "portuguese", "mpb": "portuguese", "sertanejo": "portuguese",
    "pagode": "portuguese", "forro": "portuguese", "samba": "portuguese",
    "french": "french", "german": "german", "swedish": "swedish",
    "turkish": "turkish", "iranian": "persian", "indian": "hindi",
    "malay": "malay",
}


GENRE_FEELING = {
    "sad": "sad", "emo": "sad",
    "romance": "romantic",
    "sleep": "calm", "study": "calm", "chill": "calm", "ambient": "calm",
    "new-age": "calm", "piano": "calm",
    "happy": "happy", "children": "happy", "kids": "happy", "disney": "happy",
    "comedy": "happy",
    "party": "energetic", "club": "energetic", "hardstyle": "energetic",
    "metal": "intense", "black-metal": "intense", "death-metal": "intense",
    "heavy-metal": "intense", "metalcore": "intense", "grindcore": "intense",
    "hardcore": "intense", "industrial": "intense",
}


def language_of(title, genres):
    for g in genres:  # the tag is the label we trust
        if g in GENRE_LANGUAGE:
            return GENRE_LANGUAGE[g]
    if re.search(r"[\uac00-\ud7af]", title):  # fallback: no tag gives a language
        return "korean"
    if re.search(r"[\u3040-\u30ff]", title):
        return "japanese"
    if re.search(r"[\u4e00-\u9fff]", title):
        return "chinese"
    return "english/other"


def feeling_of(genres, valence, energy, danceability, tempo):
    for g in genres:
        if g in GENRE_FEELING:
            return GENRE_FEELING[g]
    arousal = 0.5 * energy + 0.3 * danceability + 0.2 * min(tempo / 180, 1)
    if valence >= 0.5:
        return "energetic" if arousal >= 0.6 else "happy" if arousal >= 0.45 else "calm"
    return "intense" if arousal >= 0.6 else "sad"


def download(url, path):
    """Fetch to a temporary name, so `path` only ever exists as a complete file."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    part = path + ".part"
    try:
        urllib.request.urlretrieve(url, part)
        os.replace(part, path)
    finally:
        if os.path.exists(part):
            os.remove(part)


def load_catalogue():
    if not os.path.exists(PATH):
        print("downloading catalogue ...")
        download(URL, PATH)
    df = pd.read_csv(PATH, index_col=0).dropna(subset=["track_name", "artists"])
    # the same track appears once per genre: merge into one row with all genres
    genres = df.groupby("track_id")["track_genre"].agg(lambda s: sorted(set(s)))
    df = df.drop_duplicates("track_id").set_index("track_id")
    df["genres"] = genres
    df["language"] = [language_of(t, g) for t, g in zip(df.track_name, df.genres)]
    df["feeling"] = [feeling_of(*r) for r in
                     zip(df.genres, df.valence, df.energy, df.danceability, df.tempo)]
    return df.reset_index()


def build_features(df, weights=WEIGHTS):
    blocks = {}
    all_genres = sorted({g for gs in df.genres for g in gs})
    col = {g: i for i, g in enumerate(all_genres)}
    rows = [i for i, gs in enumerate(df.genres) for _ in gs]
    cols = [col[g] for gs in df.genres for g in gs]
    blocks["type"] = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                                       shape=(len(df), len(all_genres)))
    blocks["language"] = sparse.csr_matrix(pd.get_dummies(df.language).values.astype(float))
    blocks["feeling"] = sparse.csr_matrix(pd.get_dummies(df.feeling).values.astype(float))
    blocks["sound"] = sparse.csr_matrix(StandardScaler().fit_transform(df[AUDIO]))
    X = sparse.hstack([weights[k] * normalize(b) for k, b in blocks.items()]).tocsr()
    return normalize(X)  # rows unit length -> dot product = cosine similarity
