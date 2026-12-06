"""Checks for the Liked Songs and same-singer rules: python tests.py"""
import pandas as pd

from recommend import (ARTIST_WINDOW_DAYS, LESS_LIKE_WEIGHT, LIBRARY_RESET_DAYS,
                       LATER_SKIP_RATIO, LIBRARY_SKIP_WEIGHT, signals)

NOW = pd.Timestamp("2026-12-06", tz="UTC")


def h(rows):
    rows = rows + [("anchor", NOW, 200_000, False)]  # fixes "now"
    return pd.DataFrame(rows, columns=["track_id", "ts", "ms_played", "skipped"])


def days(n):
    return NOW - pd.Timedelta(days=n)


# a normal skip gets the full penalty and never expires
_, w, _ = signals(h([("a", days(60), 5_000, True)]))
assert w["a"] == 1.0

# a Liked Songs skip gets the small penalty ...
_, w, _ = signals(h([("a", days(2), 5_000, True)]), library={"a"})
assert w["a"] == LIBRARY_SKIP_WEIGHT
# ... and is forgotten after a week
_, w, _ = signals(h([("a", days(LIBRARY_RESET_DAYS + 1), 5_000, True)]), library={"a"})
assert "a" not in w.index
# ... and the song stays in the liked profile despite being skipped more than played
liked, _, _ = signals(h([("a", days(20), 200_000, False)] + [("a", days(1), 5_000, True)] * 3),
                      library={"a"})
assert "a" in liked.index

# same-singer bonus: on for a played artist, off if the artist was skipped inside the window
import numpy as np
from scipy import sparse
from recommend import ARTIST_BONUS, Scorer
cat = pd.DataFrame({"track_id": ["anchor", "a1", "a2", "b1", "b2"],
                    "artists": ["Z", "A", "A", "B", "B"]})
X = sparse.identity(5, format="csr")
hist = h([("a1", days(3), 200_000, False), ("b1", days(3), 200_000, False),
          ("b1", days(1), 5_000, True), ("b1", days(1), 5_000, True)])
sc = Scorer(cat, X, hist)
assert sc.bonus[2] == ARTIST_BONUS   # A played, never skipped -> bonus
assert sc.bonus[4] == 0              # B skipped this month -> no bonus
hist_old = h([("a1", days(10), 200_000, False), ("b1", days(10), 200_000, False),
              ("b1", days(ARTIST_WINDOW_DAYS + 5), 5_000, True)])
assert Scorer(cat, X, hist_old).bonus[4] == ARTIST_BONUS  # skip outside window -> bonus back
# graded skips (learned step): under 30 s = 1, later = LATER_SKIP_RATIO
dh = h
_, w, _ = signals(dh([("early", days(1), 4_000, True), ("late", days(1), 170_000, True)]))
assert w["early"] == 1.0 and w["late"] == LATER_SKIP_RATIO
_, w, _ = signals(dh([("late", days(1), 170_000, True)]), graded=False)
assert w["late"] == 1.0
# graded Liked Songs skip = 0.3 x severity
_, w, _ = signals(dh([("a", days(1), 100_000, True)]), library={"a"})
assert abs(w["a"] - LIBRARY_SKIP_WEIGHT * LATER_SKIP_RATIO) < 1e-9
# a late skip of a played song no longer outweighs the play
liked, w, _ = signals(dh([("a", days(1), 200_000, False), ("a", days(1), 180_000, True)]))
assert "a" in liked.index and "a" not in w.index

# less like this: strongest penalty, overrides library, drops song from liked profile
liked, w, _ = signals(dh([("a", days(1), 200_000, False)]), library={"a"}, less_like={"a"})
assert w["a"] == LESS_LIKE_WEIGHT and "a" not in liked.index
# ... and removes the same-singer bonus, also when used live in a session
cat2 = cat.assign(duration_ms=200_000)
sc = Scorer(cat2, X, h([("a1", days(3), 200_000, False)]), less_like={"a2"})
assert sc.bonus[2] == 0 and 2 in sc.heard
sc = Scorer(cat2, X, h([("a1", days(3), 200_000, False)]))
assert sc.bonus[2] == ARTIST_BONUS
sc.less_like_this(2)
assert sc.bonus[2] == 0 and sc.skip_sim[2] == LESS_LIKE_WEIGHT
# only early skips cancel the artist bonus
sc = Scorer(cat2, X, h([("a1", days(3), 200_000, False), ("a1", days(1), 190_000, True)]))
assert sc.bonus[2] == ARTIST_BONUS

# a completed play moves the liked profile toward that song
sc = Scorer(cat2, X, h([("a1", days(3), 200_000, False)]))
before = sc.like_sim[3]
sc.add_play(3)
assert sc.like_sim[3] > before

print("all checks passed")
