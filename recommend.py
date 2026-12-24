"""Skip-aware content-based recommender.

  liked profile  = recency-weighted centroid of songs played to the end,
                   so a song looped 5 times counts 5x
  skip penalty   = weighted similarity to the closest skipped song.
                   Graded, learned from real Spotify skips (learn_weights.py):
                   a skip under 30 s counts 1, any later skip 0.3.
                   Liked Songs skips x0.3 and reset after 7 days (mood skip).
  less like this = explicit "not for me": weight 1.5, never expires,
                   removes the song from the liked profile and the artist bonus
  artist bonus   = +ARTIST_BONUS for artists you played with no skip of
                   them in the last ARTIST_WINDOW_DAYS
  score          = sim(liked profile) - LAMBDA * skip penalty + artist bonus
  top-k          = diversity re-ranking (MMR) of the best 300
  random play    = score-weighted draws, re-scored after every song;
                   optional exploration (--explore 0.1) for discovering new genres

Usage:
  python recommend.py                          # demo with a made-up history
  python recommend.py --history Streaming_History_Audio_*.json --library YourLibrary.json
  python recommend.py --shuffle                # random-play mode demo
  python recommend.py --less-like-this <track_id or spotify:track:uri> ...
"""
import argparse
import json

import numpy as np
import pandas as pd
from sklearn.preprocessing import normalize

from features import build_features, load_catalogue

SKIP_MS = 30_000          # played less than 30 s = skip
HALF_LIFE_DAYS = 14       # a play two weeks ago counts half as much as today
LAMBDA = 0.6              # skip penalty strength, learned (90% CI 0.53-0.65)
LATER_SKIP_RATIO = 0.3    # skip after 30 s vs under 30 s, learned (learned_weights.json)
LIBRARY_SKIP_WEIGHT = 0.3 # skipping a Liked Songs track is a weaker signal
LIBRARY_RESET_DAYS = 7    # ... and is forgotten after a week
ARTIST_BONUS = 0.1        # same-singer boost
ARTIST_WINDOW_DAYS = 30   # a skip of the artist in this window cancels the boost
MAX_PER_ARTIST = 3        # keep the list from becoming one artist
LESS_LIKE_WEIGHT = 1.5    # stronger than any skip (max graded skip = 1)
DIVERSITY = 0.8           # MMR trade-off: 1 = pure score, lower = more varied list
MMR_POOL = 300
ARTIST_BLOCK_SEVERITY = 0.5  # only early skips (< half played) cancel the artist bonus


def artists_of(s):
    return set(s.split(";"))


def severity(ms_played, graded=True):
    """How strong a skip is. Real Spotify skips show a step, not a slope:
    a very brief skip carries ~3x the signal of any later one (learn_weights.py)."""
    ms = np.asarray(ms_played, dtype=float)
    if not graded:
        return np.ones(len(ms))
    return np.where(ms < SKIP_MS, 1.0, LATER_SKIP_RATIO)


def signals(history, library=frozenset(), less_like=frozenset(), graded=True):
    """-> liked weights, skip weights (track_id -> penalty weight), per-play table.
    history needs track_id, ts, ms_played, skipped; duration_ms optional."""
    h = history.copy()
    h["ts"] = pd.to_datetime(h.ts, utc=True)
    now = h.ts.max()
    h["age"] = (now - h.ts).dt.total_seconds() / 86400
    h["is_skip"] = h.skipped.fillna(False).astype(bool) | (h.ms_played < SKIP_MS)
    h["w"] = 0.5 ** (h.age / HALF_LIFE_DAYS)
    h["sev"] = np.where(h.is_skip, severity(h.ms_played, graded), 0.0)
    h["ws"] = h.w * h.sev  # recency x severity
    like = h[~h.is_skip].groupby("track_id").w.sum()
    skip = h[h.is_skip].groupby("track_id").ws.sum()
    per = pd.DataFrame({"like": like, "skip": skip}).fillna(0)
    in_lib = per.index.isin(library)

    liked = per.like[((per.like > per.skip) | (in_lib & (per.like > 0))) & ~per.index.isin(less_like)]
    # normal songs: skipped more than liked -> penalty = mean severity, no expiry
    sev = h[h.is_skip].groupby("track_id").sev.mean()
    bad = per.index[~in_lib & (per.skip > 0) & (per.skip >= per.like)]
    skip_w = sev[bad]
    # Liked Songs: skips in the last week -> small penalty, then reset
    recent = h[h.is_skip & h.track_id.isin(library) & (h.age < LIBRARY_RESET_DAYS)]
    skip_w = pd.concat([skip_w, LIBRARY_SKIP_WEIGHT * recent.groupby("track_id").sev.mean()])
    # less like this overrides everything
    skip_w = skip_w[~skip_w.index.isin(less_like)]
    skip_w = pd.concat([skip_w, pd.Series(LESS_LIKE_WEIGHT, index=sorted(less_like))])
    return liked, skip_w, h


class Scorer:
    """Holds the score of every catalogue song; skips can be added one at a time."""

    def __init__(self, df, X, history, library=frozenset(), lam=LAMBDA, artist_bonus=ARTIST_BONUS,
                 less_like=frozenset(), graded=True):
        self.df, self.X, self.lam, self.library = df, X, lam, set(library)
        self.pos = {t: i for i, t in enumerate(df.track_id)}
        less_like = {t for t in less_like if t in self.pos}
        history = history[history.track_id.isin(self.pos)].copy()
        liked, skip_w, h = signals(history, self.library, less_like, graded)
        li = np.array([self.pos[t] for t in liked.index], dtype=int)
        self.pvec = np.asarray(X[li].T @ liked.values).ravel() if len(li) else np.zeros(X.shape[1])
        self._update_like()
        self.skip_sim = np.zeros(len(df))
        for t, w in skip_w.items():
            self.add_skip(self.pos[t], w)

        # same-singer bonus: played artists minus artists skipped in the window
        art = df.set_index("track_id").artists
        liked_art = set().union(*[artists_of(art[t]) for t in liked.index]) if len(liked) else set()
        recent = h[h.is_skip & (h.sev >= ARTIST_BLOCK_SEVERITY)
                   & (h.age < ARTIST_WINDOW_DAYS) & ~h.track_id.isin(self.library)]
        blocked = set().union(*[artists_of(art[t]) for t in set(recent.track_id) | less_like])
        good = liked_art - blocked
        self.bonus = artist_bonus * df.artists.apply(lambda a: bool(artists_of(a) & good)).values
        self.heard = {self.pos[t] for t in history.track_id} | {self.pos[t] for t in less_like}
        self.artist_bonus = artist_bonus

    def _update_like(self):
        self.like_sim = np.asarray(self.X @ normalize(self.pvec.reshape(1, -1)).T).ravel()

    def add_play(self, i, w=1.0):
        """A song played to the end joins the liked profile, like one play in history."""
        self.pvec = self.pvec + w * self.X[i].toarray().ravel()
        self._update_like()

    def add_skip(self, i, w=1.0):
        """Apply one skip: penalty = max over skips of w * cos(song, skipped song)."""
        sim = (self.X @ self.X[i].T).toarray().ravel()
        self.skip_sim = np.maximum(self.skip_sim, w * sim)

    def less_like_this(self, i):
        """Explicit negative feedback: strong penalty on the song and its look-alikes,
        and no same-singer bonus for its artists."""
        self.add_skip(i, LESS_LIKE_WEIGHT)
        self.heard.add(i)
        bad = artists_of(self.df.artists.iat[i])
        hit = self.df.artists.apply(lambda a: bool(artists_of(a) & bad)).values
        self.bonus[hit] = 0.0

    def scores(self):
        s = self.like_sim - self.lam * self.skip_sim + self.bonus
        s[list(self.heard)] = -np.inf  # never re-recommend heard songs
        return s

    def top(self, k=10, diversity=DIVERSITY):
        """Maximal marginal relevance: each pick maximises
        diversity * score - (1 - diversity) * max sim(already picked)."""
        s = self.scores()
        pool = np.argsort(-s)[:MMR_POOL]
        S = (self.X[pool] @ self.X[pool].T).toarray()
        picked, count, max_sim = [], {}, np.zeros(len(pool))
        free = np.ones(len(pool), bool)
        while len(picked) < k and free.any():
            gain = np.where(free, diversity * s[pool] - (1 - diversity) * max_sim, -np.inf)
            j = int(np.argmax(gain))
            free[j] = False
            a = self.df.artists.iat[pool[j]]
            if count.get(a, 0) >= MAX_PER_ARTIST:
                continue
            count[a] = count.get(a, 0) + 1
            picked.append(pool[j])
            max_sim = np.maximum(max_sim, S[j])
        return self.table(picked, s)

    def table(self, idx, s):
        out = self.df.iloc[idx][["track_name", "artists", "genres", "language", "feeling"]].copy()
        out["like_sim"], out["skip_sim"] = self.like_sim[idx], self.skip_sim[idx]
        out["bonus"], out["score"] = self.bonus[idx], s[idx]
        return out.round(3)


def recommend(df, X, history, k=10, lam=LAMBDA, library=frozenset(), artist_bonus=ARTIST_BONUS,
              less_like=frozenset(), graded=True, diversity=DIVERSITY):
    return Scorer(df, X, history, library, lam, artist_bonus, less_like, graded).top(k, diversity)


class Shuffle:
    """Random-play mode: draw from the best POOL songs at random, weighted by score.
    With probability EXPLORE draw instead from ranks POOL..EXPLORE_POOL, songs a bit
    outside your usual taste. A skip removes the song, applies its penalty once and
    re-scores; a song played to the end joins the liked profile (so a discovery sticks)."""

    POOL, TEMP, EXPLORE, EXPLORE_POOL = 200, 0.05, 0.0, 2000  # explore is opt-in, see README

    def __init__(self, scorer, seed=0, explore=EXPLORE):
        self.sc, self.rng, self.explore = scorer, np.random.default_rng(seed), explore

    def next(self):
        s = self.sc.scores()
        order = np.argsort(-s)
        unheard = order[~np.isneginf(s[order])]
        if len(unheard) == 0:
            raise ValueError("No unheard tracks remaining in catalogue")
        explore_pool = unheard[self.POOL:self.EXPLORE_POOL]
        if self.rng.random() < self.explore and len(explore_pool) > 0:
            i = int(self.rng.choice(explore_pool))
        else:
            pool = unheard[:self.POOL]
            p = np.exp((s[pool] - s[pool].max()) / self.TEMP)
            i = int(self.rng.choice(pool, p=p / p.sum()))
        self.sc.heard.add(i)  # played or skipped, it leaves the queue
        return i

    def played(self, i):
        self.sc.add_play(i)

    def skip(self, i, ms_played=0):
        """ms_played: how far into the song the skip came (graded penalty)."""
        sev = severity([ms_played])[0]
        w = LIBRARY_SKIP_WEIGHT if self.sc.df.track_id.iat[i] in self.sc.library else 1.0
        self.sc.add_skip(i, w * sev)

    def less_like_this(self, i):
        self.sc.less_like_this(i)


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
    ap.add_argument("--less-like-this", nargs="*", default=[], metavar="TRACK",
                    help="track ids or spotify:track: uris you never want this kind of song from")
    ap.add_argument("--explore", type=float, default=Shuffle.EXPLORE,
                    help="random play: share of picks from outside your usual taste, e.g. 0.1")
    ap.add_argument("-k", type=int, default=10)
    a = ap.parse_args()
    pd.set_option("display.width", 200)
    df = load_catalogue()
    X = build_features(df)
    if a.history:
        hist, lib = load_spotify_export(a.history), load_library(a.library) if a.library else set()
    else:
        hist, lib = demo_history(df)
    less = {t.split(":")[-1] for t in a.less_like_this}
    sc = Scorer(df, X, hist, lib, less_like=less)
    if not a.shuffle:
        print(sc.top(a.k).to_string(index=False))
    else:
        sh = Shuffle(sc, explore=a.explore)
        for n in range(a.k):
            i = sh.next()
            r = df.iloc[i]
            skip = r.feeling != "sad"
            print(f"{n + 1:2d}. {'SKIP' if skip else 'play'}  {r.feeling:9s} {r.artists[:20]:20s} {r.track_name[:40]}")
            sh.skip(i) if skip else sh.played(i)
