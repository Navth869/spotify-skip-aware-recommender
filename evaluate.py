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
  ours     - liked profile minus skip penalty (LAMBDA = 1) plus same-singer bonus
  ours_no_genre - same as ours but the genre block is switched off, so the
                  model must work from language, theme and sound alone.
                  This is the fairer test: genre is also the ground truth.
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from features import WEIGHTS, build_features, load_catalogue
from recommend import Scorer, Shuffle, recommend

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
    res = {m: [] for m in ["gfg", "no_skip", "ours_hand_set_lambda_1", "ours", "ours_no_genre"]}
    for liked, skipped in pairs:
        hist, loop_song = make_history(df, by_genre, liked, skipped, rng)
        heard = [pos[t] for t in hist.track_id]
        recs = {"gfg": gfg(df, T, pos[loop_song], heard),
                "no_skip": recommend(df, X, hist, lam=0.0),
                "ours_hand_set_lambda_1": recommend(df, X, hist, lam=1.0),
                "ours": recommend(df, X, hist),
                "ours_no_genre": recommend(df, X0, hist)}
        for m, r in recs.items():
            res[m].append((r.genres.apply(lambda g: liked in g).mean(),
                           r.genres.apply(lambda g: skipped in g).mean()))
    return pd.DataFrame({m: np.mean(v, axis=0) for m, v in res.items()},
                        index=["hit@10", "skip@10"]).T.round(3)


def shuffle_eval(df, X, rng, n_users=100, n_plays=20):
    """Random play when today's mood differs: the listener skips any song whose
    feeling is not today's mood. Re-scoring after each skip vs a static queue."""
    by_genre = df.explode("genres").groupby("genres").track_id.apply(np.array)
    genres = [g for g in by_genre.index if len(by_genre[g]) > 500]
    out = {"static": [], "rescored": []}
    for u in range(n_users):
        liked = rng.choice(genres)
        hist, _ = make_history(df, by_genre, liked, rng.choice(genres), rng)
        mood = rng.choice(df[df.genres.apply(lambda g: liked in g)].feeling)
        for mode in out:
            sh = Shuffle(Scorer(df, X, hist), seed=u, explore=0.0)
            skips = 0
            for _ in range(n_plays):
                i = sh.next()
                if df.feeling.iat[i] != mood:
                    skips += 1
                    if mode == "rescored":
                        sh.skip(i)
                elif mode == "rescored":
                    sh.played(i)
            out[mode].append(skips / n_plays)
    return pd.Series({m: np.mean(v) for m, v in out.items()}, name="skip rate").round(3)


def graded_eval(df, X, rng, n_users=150):
    """Listener also skips 4 liked-genre songs near the end (tired of them, not a dislike),
    and gives 'less like this' on 2 disliked-genre songs instead of skipping them."""
    by_genre = df.explode("genres").groupby("genres").track_id.apply(np.array)
    genres = [g for g in by_genre.index if len(by_genre[g]) > 500]
    dur = df.set_index("track_id").duration_ms
    t0 = pd.Timestamp("2026-12-06", tz="UTC")
    rows = {"binary skips": [], "graded skips": [], "graded + less like this": []}
    for _ in range(n_users):
        liked, disliked = rng.choice(genres, 2, replace=False)
        hist, _ = make_history(df, by_genre, liked, disliked, rng)
        hist = hist[~hist.track_id.isin(by_genre[disliked])]  # replace S skips below
        late = rng.choice(np.setdiff1d(by_genre[liked], hist.track_id), 4, replace=False)
        hist = pd.concat([hist, pd.DataFrame(
            [(t, t0 - pd.Timedelta(days=1), int(0.85 * dur[t]), True) for t in late],
            columns=hist.columns)])
        bad = rng.choice(by_genre[disliked], 2, replace=False)
        early = pd.DataFrame([(t, t0, 3_000, True) for t in bad], columns=hist.columns)
        for name, h, kw in [("binary skips", pd.concat([hist, early]), {"graded": False}),
                            ("graded skips", pd.concat([hist, early]), {}),
                            ("graded + less like this", hist, {"less_like": set(bad)})]:
            r = recommend(df, X, h, **kw)
            rows[name].append((r.genres.apply(lambda g: liked in g).mean(),
                               r.genres.apply(lambda g: disliked in g).mean()))
    return pd.DataFrame({m: np.mean(v, axis=0) for m, v in rows.items()},
                        index=["hit@10", "skip@10"]).T.round(3)


def diversity_eval(df, X, rng, n_users=100, levels=(1.0, 0.9, 0.8, 0.7, 0.6)):
    """Trade-off of MMR re-ranking: relevance (hit@10) vs variety of the top 10."""
    by_genre = df.explode("genres").groupby("genres").track_id.apply(np.array)
    genres = [g for g in by_genre.index if len(by_genre[g]) > 500]
    res = {d: [] for d in levels}
    for _ in range(n_users):
        liked, disliked = rng.choice(genres, 2, replace=False)
        hist, _ = make_history(df, by_genre, liked, disliked, rng)
        sc = Scorer(df, X, hist)
        for d in levels:
            r = sc.top(10, diversity=d)
            idx = list(r.index)
            S = (X[idx] @ X[idx].T).toarray()
            res[d].append((r.genres.apply(lambda g: liked in g).mean(),
                           1 - S[np.triu_indices(len(idx), 1)].mean(),
                           r.artists.nunique(), r.feeling.nunique()))
    out = pd.DataFrame({d: np.mean(v, axis=0) for d, v in res.items()},
                       index=["hit@10", "list diversity", "artists", "feelings"]).T
    out.index.name = "DIVERSITY"
    return out.round(3)


def explore_eval(df, X, rng, n_users=100, n_plays=30, levels=(0.0, 0.1, 0.2)):
    """Listener also likes a nearby genre L2 that is absent from the history.
    Plays L or L2 songs to the end, skips anything else at once."""
    by_genre = df.explode("genres").groupby("genres").track_id.apply(np.array)
    genres = [g for g in by_genre.index if len(by_genre[g]) > 500]
    pos = {t: i for i, t in enumerate(df.track_id)}
    cent = {g: np.asarray(X[[pos[t] for t in by_genre[g]]].mean(0)).ravel() for g in genres}
    res = {e: [] for e in levels}
    for u in range(n_users):
        liked, disliked = rng.choice(genres, 2, replace=False)
        near = sorted((g for g in genres if g not in (liked, disliked)),
                      key=lambda g: -cent[g] @ cent[liked])
        hidden = near[rng.integers(1, 6)]  # 2nd-6th closest genre
        hist, _ = make_history(df, by_genre, liked, disliked, rng)
        hist = hist[~hist.track_id.isin(by_genre[hidden])]
        for e in levels:
            sh = Shuffle(Scorer(df, X, hist), seed=u, explore=e)
            skips = found = 0
            for _ in range(n_plays):
                i = sh.next()
                g = df.genres.iat[i]
                if hidden in g:
                    found += 1
                if liked in g or hidden in g:
                    sh.played(i)
                else:
                    skips += 1
                    sh.skip(i)
            res[e].append((skips / n_plays, found))
    out = pd.DataFrame({e: np.mean(v, axis=0) for e, v in res.items()},
                       index=["skip rate", "hidden-genre songs found"]).T
    out.index.name = "EXPLORE"
    return out.round(3)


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
    print(run(df, X, X0, T, near_pairs, rng).to_string(), "\n")
    print("Random play, listener skips songs not matching today's feeling (100 listeners x 20 plays)")
    print(shuffle_eval(df, X, rng).to_string(), "\n")
    print("Late skips of liked songs + 2 disliked songs (150 listeners)")
    print(graded_eval(df, X, rng).to_string(), "\n")
    print("Diversity re-ranking on random pairs (100 listeners)")
    print(diversity_eval(df, X, rng).to_string(), "\n")
    print(f"Exploration in random play: hidden nearby genre, 30 plays (100 listeners)")
    print(explore_eval(df, X, rng).to_string())
