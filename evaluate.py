"""Offline check with simulated listeners (no real user logs are public).

Each listener has a hidden liked genre L and a disliked genre S.
History = 3 songs from L looped 5x, 5 songs from L played once,
          8 songs from S skipped, 4 random songs played once (noise).
For 10 recommendations we report
  hit@10  = share in genre L (higher is better)
  skip@10 = share in genre S, i.e. songs the user would likely skip (lower is better)

Methods
  gfg      - GeeksforGeeks tutorial: TF-IDF(genre+artist+title), cosine to the most-looped song
  no_skip  - our features, liked profile only (LAMBDA = 0)
  ours     - liked profile minus skip penalty (LAMBDA = 1)
  ours_no_genre - same as ours but the genre block is switched off, so the
                  model must work from language, theme and sound alone.
                  This is the fairer test: genre is also the ground truth.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from features import WEIGHTS, build_features, load_catalogue
from recommend import recommend

N_USERS = 150
NEAR_PAIRS = [("cantopop", "mandopop"), ("j-pop", "k-pop"), ("k-pop", "j-pop"),
              ("mandopop", "cantopop"), ("spanish", "brazil"), ("french", "german")]


def make_history(df, by_genre, liked, skipped, rng):
    t0, rows = pd.Timestamp("2026-12-06", tz="UTC"), []
    L = rng.choice(by_genre[liked], 8, replace=False)
    for t in L[:3]:
        rows += [(t, t0 - pd.Timedelta(hours=int(rng.integers(0, 72))), 200_000, False) for _ in range(5)]
    for t in L[3:]:
        rows.append((t, t0 - pd.Timedelta(days=int(rng.integers(1, 30))), 200_000, False))
    for t in rng.choice(by_genre[skipped], 8, replace=False):
        rows.append((t, t0 - pd.Timedelta(days=int(rng.integers(0, 10))), 8_000, True))
    for t in rng.choice(df.track_id, 4, replace=False):
        rows.append((t, t0 - pd.Timedelta(days=int(rng.integers(0, 30))), 200_000, False))
    return pd.DataFrame(rows, columns=["track_id", "ts", "ms_played", "skipped"]), L[0]


def gfg(df, T, seed_idx, heard, k=10):
    sim = (T @ T[seed_idx].T).toarray().ravel()
    sim[heard] = -np.inf
    return df.iloc[np.argsort(-sim)[:k]]


def run(df, X, X0, T, pairs, rng):
    by_genre = df.explode("genres").groupby("genres").track_id.apply(np.array)
    pos = {t: i for i, t in enumerate(df.track_id)}
    res = {m: [] for m in ["gfg", "no_skip", "ours", "ours_no_genre"]}
    for liked, skipped in pairs:
        hist, loop_song = make_history(df, by_genre, liked, skipped, rng)
        heard = [pos[t] for t in hist.track_id]
        recs = {"gfg": gfg(df, T, pos[loop_song], heard),
                "no_skip": recommend(df, X, hist, lam=0.0),
                "ours": recommend(df, X, hist, lam=1.0),
                "ours_no_genre": recommend(df, X0, hist, lam=1.0)}
        for m, r in recs.items():
            res[m].append((r.genres.apply(lambda g: liked in g).mean(),
                           r.genres.apply(lambda g: skipped in g).mean()))
    return pd.DataFrame({m: np.mean(v, axis=0) for m, v in res.items()},
                        index=["hit@10", "skip@10"]).T.round(3)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    df = load_catalogue()
    X = build_features(df)
    X0 = build_features(df, {**WEIGHTS, "type": 0.0})
    T = TfidfVectorizer(stop_words="english").fit_transform(
        df.genres.str.join(" ") + " " + df.artists + " " + df.track_name)
    genres = sorted({g for gs in df.genres for g in gs})
    random_pairs = [tuple(rng.choice(genres, 2, replace=False)) for _ in range(N_USERS)]
    near_pairs = [NEAR_PAIRS[i % len(NEAR_PAIRS)] for i in range(N_USERS)]
    print(f"Random liked/disliked genres ({N_USERS} listeners)")
    print(run(df, X, X0, T, random_pairs, rng).to_string(), "\n")
    print(f"Near-miss pairs, similar sound but different language ({N_USERS} listeners)")
    print(run(df, X, X0, T, near_pairs, rng).to_string())
