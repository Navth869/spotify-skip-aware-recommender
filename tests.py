"""Checks for the Liked Songs and same-singer rules: python tests.py"""
import pandas as pd

from recommend import ARTIST_WINDOW_DAYS, LIBRARY_RESET_DAYS, LIBRARY_SKIP_WEIGHT, signals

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
print("all checks passed")
