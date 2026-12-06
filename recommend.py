"""Skip-aware content-based recommender.

  liked profile  = recency-weighted centroid of songs played to the end,
                   so a song looped 5 times counts 5x
  skip penalty   = similarity to the closest skipped song
  score          = sim(liked profile) - LAMBDA * sim(closest skip)

Usage:
  python recommend.py                         # demo with a made-up history
  python recommend.py --history StreamingHistory_music_0.json [more.json ...]
The JSON files are Spotify's "Extended streaming history" export.
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from features import build_features, load_catalogue

SKIP_MS = 30_000      # played less than 30 s = skip
HALF_LIFE_DAYS = 14   # a play two weeks ago counts half as much as today
LAMBDA = 1.0          # strength of the skip penalty


def signals(history, now=None):
    """history: DataFrame[track_id, ts, ms_played, skipped] -> (liked weights, skipped ids)."""
    h = history.copy()
    h["ts"] = pd.to_datetime(h.ts, utc=True)
    now = now or h.ts.max()
    h["is_skip"] = h.skipped.fillna(False).astype(bool) | (h.ms_played < SKIP_MS)
    h["w"] = 0.5 ** ((now - h.ts).dt.total_seconds() / 86400 / HALF_LIFE_DAYS)
    per = h.groupby("track_id").apply(
        lambda g: pd.Series({"like": g.w[~g.is_skip].sum(), "skip": g.w[g.is_skip].sum()}),
        include_groups=False)
    liked = per.like[per.like > per.skip]
    skipped = per.index[per.skip >= per.like].tolist()
    return liked, skipped


def recommend(df, X, history, k=10, lam=LAMBDA):
    pos = {t: i for i, t in enumerate(df.track_id)}
    liked, skipped = signals(history[history.track_id.isin(pos)])
    li = np.array([pos[t] for t in liked.index])
    si = np.array([pos[t] for t in skipped], dtype=int)

    profile = normalize(np.asarray(X[li].T @ liked.values).reshape(1, -1))
    like_sim = np.asarray(X @ profile.T).ravel()
    skip_sim = (X @ X[si].T).max(axis=1).toarray().ravel() if len(si) else np.zeros(len(df))
    score = like_sim - lam * skip_sim
    score[[pos[t] for t in history.track_id if t in pos]] = -np.inf  # never re-recommend heard songs

    top = np.argsort(-score)[:k]
    out = df.iloc[top][["track_name", "artists", "genres", "language", "mood"]].copy()
    out["like_sim"], out["skip_sim"], out["score"] = like_sim[top], skip_sim[top], score[top]
    return out.round(3)


def load_spotify_export(paths):
    rows = []
    for p in paths:
        rows += json.load(open(p, encoding="utf-8"))
    h = pd.DataFrame(rows).dropna(subset=["spotify_track_uri"])
    return pd.DataFrame({"track_id": h.spotify_track_uri.str.split(":").str[-1],
                         "ts": h.ts, "ms_played": h.ms_played,
                         "skipped": h.get("skipped", False)})


def demo_history(df, seed=0):
    """Loops 3 cantopop songs, finishes a few acoustic ones, skips k-pop and EDM."""
    rng = np.random.default_rng(seed)
    pick = lambda g, n: df[df.genres.apply(lambda x: g in x)].sample(n, random_state=seed).track_id
    rows, t0 = [], pd.Timestamp("2026-12-06", tz="UTC")
    for t in pick("cantopop", 3):
        rows += [(t, t0 - pd.Timedelta(hours=int(h)), 200_000, False) for h in rng.integers(0, 72, 6)]
    for t in pick("acoustic", 4):
        rows.append((t, t0 - pd.Timedelta(days=int(rng.integers(1, 30))), 200_000, False))
    for g in ["k-pop", "edm"]:
        for t in pick(g, 5):
            rows.append((t, t0 - pd.Timedelta(days=int(rng.integers(0, 10))), 8_000, True))
    return pd.DataFrame(rows, columns=["track_id", "ts", "ms_played", "skipped"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", nargs="*")
    ap.add_argument("-k", type=int, default=10)
    a = ap.parse_args()
    df = load_catalogue()
    X = build_features(df)
    hist = load_spotify_export(a.history) if a.history else demo_history(df)
    liked, skipped = signals(hist[hist.track_id.isin(set(df.track_id))])
    show = lambda ids: df.set_index("track_id").loc[ids, ["track_name", "genres", "language"]]
    print("Liked (weight = recency-weighted full plays):")
    print(show(liked.index).assign(weight=liked.round(2).values).to_string(), "\n")
    print("Skipped:")
    print(show(skipped).to_string(), "\n")
    pd.set_option("display.width", 200)
    print(recommend(df, X, hist, k=a.k).to_string(index=False))
