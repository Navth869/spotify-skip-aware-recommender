"""Skip-aware content-based recommender.

  liked profile  = recency-weighted centroid of songs played to the end,
                   so a song looped 5 times counts 5x
  skip penalty   = weighted similarity to the closest skipped song
                   (weight 1; 0.3 for a song in your Liked Songs, which
                   resets 7 days after the skip: a mood skip, not a dislike)
  artist bonus   = +ARTIST_BONUS for artists you played with no skip of
                   them in the last ARTIST_WINDOW_DAYS
  score          = sim(liked profile) - LAMBDA * skip penalty + artist bonus

Usage:
  python recommend.py                          # demo with a made-up history
  python recommend.py --history Streaming_History_Audio_*.json --library YourLibrary.json
  python recommend.py --shuffle                # random-play mode demo
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from features import build_features, load_catalogue

SKIP_MS = 30_000          # played less than 30 s = skip
HALF_LIFE_DAYS = 14       # a play two weeks ago counts half as much as today
LAMBDA = 1.0              # strength of the skip penalty
LIBRARY_SKIP_WEIGHT = 0.3 # skipping a Liked Songs track is a weaker signal
LIBRARY_RESET_DAYS = 7    # ... and is forgotten after a week
ARTIST_BONUS = 0.1        # same-singer boost
ARTIST_WINDOW_DAYS = 30   # a skip of the artist in this window cancels the boost
MAX_PER_ARTIST = 3        # keep the list from becoming one artist


def artists_of(s):
    return set(s.split(";"))


def signals(history, library=frozenset()):
    """-> liked weights, skip weights, now, per-play table (all indexed by track_id)."""
    h = history.copy()
    h["ts"] = pd.to_datetime(h.ts, utc=True)
    now = h.ts.max()
    h["age"] = (now - h.ts).dt.total_seconds() / 86400
    h["is_skip"] = h.skipped.fillna(False).astype(bool) | (h.ms_played < SKIP_MS)
    h["w"] = 0.5 ** (h.age / HALF_LIFE_DAYS)
    like = h[~h.is_skip].groupby("track_id").w.sum()
    skip = h[h.is_skip].groupby("track_id").w.sum()
    per = pd.DataFrame({"like": like, "skip": skip}).fillna(0)
    in_lib = per.index.isin(library)

    liked = per.like[(per.like > per.skip) | (in_lib & (per.like > 0))]
    # normal songs: skipped more than liked -> full penalty, no expiry
    skip_w = pd.Series(1.0, index=per.index[~in_lib & (per.skip >= per.like)])
    # Liked Songs: any skip in the last week -> small penalty, then reset
    recent_lib = h[h.is_skip & h.track_id.isin(library) & (h.age < LIBRARY_RESET_DAYS)].track_id.unique()
    skip_w = pd.concat([skip_w, pd.Series(LIBRARY_SKIP_WEIGHT, index=recent_lib)])
    return liked, skip_w, h


class Scorer:
    """Holds the score of every catalogue song; skips can be added one at a time."""

    def __init__(self, df, X, history, library=frozenset(), lam=LAMBDA, artist_bonus=ARTIST_BONUS):
        self.df, self.X, self.lam, self.library = df, X, lam, set(library)
        self.pos = {t: i for i, t in enumerate(df.track_id)}
        history = history[history.track_id.isin(self.pos)]
        liked, skip_w, h = signals(history, self.library)
        li = np.array([self.pos[t] for t in liked.index])
        profile = normalize(np.asarray(X[li].T @ liked.values).reshape(1, -1))
        self.like_sim = np.asarray(X @ profile.T).ravel()
        self.skip_sim = np.zeros(len(df))
        for t, w in skip_w.items():
            self.add_skip(self.pos[t], w)

        # same-singer bonus: played artists minus artists skipped in the window
        art = df.set_index("track_id").artists
        liked_art = set().union(*[artists_of(art[t]) for t in liked.index]) if len(liked) else set()
        recent = h[h.is_skip & (h.age < ARTIST_WINDOW_DAYS) & ~h.track_id.isin(self.library)]
        blocked = set().union(*[artists_of(art[t]) for t in recent.track_id]) if len(recent) else set()
        good = liked_art - blocked
        self.bonus = artist_bonus * df.artists.apply(lambda a: bool(artists_of(a) & good)).values
        self.heard = {self.pos[t] for t in history.track_id}

    def add_skip(self, i, w=1.0):
        """Apply one skip: penalty = max over skips of w * cos(song, skipped song)."""
        sim = (self.X @ self.X[i].T).toarray().ravel()
        self.skip_sim = np.maximum(self.skip_sim, w * sim)

    def scores(self):
        s = self.like_sim - self.lam * self.skip_sim + self.bonus
        s[list(self.heard)] = -np.inf  # never re-recommend heard songs
        return s

    def top(self, k=10):
        s, picked, count = self.scores(), [], {}
        for i in np.argsort(-s):
            a = self.df.artists.iat[i]
            if count.get(a, 0) < MAX_PER_ARTIST:
                picked.append(i)
                count[a] = count.get(a, 0) + 1
            if len(picked) == k:
                break
        return self.table(picked, s)

    def table(self, idx, s):
        out = self.df.iloc[idx][["track_name", "artists", "genres", "language", "feeling"]].copy()
        out["like_sim"], out["skip_sim"] = self.like_sim[idx], self.skip_sim[idx]
        out["bonus"], out["score"] = self.bonus[idx], s[idx]
        return out.round(3)


def recommend(df, X, history, k=10, lam=LAMBDA, library=frozenset(), artist_bonus=ARTIST_BONUS):
    return Scorer(df, X, history, library, lam, artist_bonus).top(k)


class Shuffle:
    """Random-play mode: draw from the best POOL songs at random, weighted by score.
    A skip removes the song, applies its penalty once, and re-scores the rest."""

    POOL, TEMP = 200, 0.05

    def __init__(self, scorer, seed=0):
        self.sc, self.rng = scorer, np.random.default_rng(seed)

    def next(self):
        s = self.sc.scores()
        pool = np.argsort(-s)[:self.POOL]
        p = np.exp((s[pool] - s[pool].max()) / self.TEMP)
        i = int(self.rng.choice(pool, p=p / p.sum()))
        self.sc.heard.add(i)  # played or skipped, it leaves the queue
        return i

    def skip(self, i):
        w = LIBRARY_SKIP_WEIGHT if self.sc.df.track_id.iat[i] in self.sc.library else 1.0
        self.sc.add_skip(i, w)


def load_spotify_export(paths):
    rows = []
    for p in paths:
        rows += json.load(open(p, encoding="utf-8"))
    h = pd.DataFrame(rows).dropna(subset=["spotify_track_uri"])
    return pd.DataFrame({"track_id": h.spotify_track_uri.str.split(":").str[-1],
                         "ts": h.ts, "ms_played": h.ms_played,
                         "skipped": h.get("skipped", False)})


def load_library(path):
    tracks = json.load(open(path, encoding="utf-8")).get("tracks", [])
    return {t["uri"].split(":")[-1] for t in tracks if t.get("uri")}


def demo_history(df, seed=0):
    """Loops 3 cantopop songs, finishes a few acoustic ones, skips k-pop and EDM.
    One acoustic song is in Liked Songs and was skipped yesterday (mood skip)."""
    rng = np.random.default_rng(seed)
    pick = lambda g, n: df[df.genres.apply(lambda x: g in x)].sample(n, random_state=seed).track_id
    rows, t0 = [], pd.Timestamp("2026-12-06", tz="UTC")
    for t in pick("cantopop", 3):
        rows += [(t, t0 - pd.Timedelta(hours=int(h)), 200_000, False) for h in rng.integers(0, 72, 6)]
    acoustic = list(pick("acoustic", 4))
    for t in acoustic:
        rows.append((t, t0 - pd.Timedelta(days=int(rng.integers(1, 30))), 200_000, False))
    rows.append((acoustic[0], t0 - pd.Timedelta(days=1), 5_000, True))
    for g in ["k-pop", "edm"]:
        for t in pick(g, 5):
            rows.append((t, t0 - pd.Timedelta(days=int(rng.integers(0, 10))), 8_000, True))
    hist = pd.DataFrame(rows, columns=["track_id", "ts", "ms_played", "skipped"])
    return hist, {acoustic[0]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--history", nargs="*")
    ap.add_argument("--library", help="YourLibrary.json from the Spotify export")
    ap.add_argument("--shuffle", action="store_true", help="random-play demo: today's mood is sad, skip anything else")
    ap.add_argument("-k", type=int, default=10)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    df = load_catalogue()
    X = build_features(df)
    if a.history:
        hist, lib = load_spotify_export(a.history), load_library(a.library) if a.library else set()
    else:
        hist, lib = demo_history(df)
    sc = Scorer(df, X, hist, lib)
    if not a.shuffle:
        print(sc.top(a.k).to_string(index=False))
    else:
        sh = Shuffle(sc)
        for n in range(a.k):
            i = sh.next()
            r = df.iloc[i]
            skip = r.feeling != "sad"
            print(f"{n + 1:2d}. {'SKIP' if skip else 'play'}  {r.feeling:9s} {r.artists[:20]:20s} {r.track_name[:40]}")
            if skip:
                sh.skip(i)
