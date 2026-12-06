"""Learn the skip-penalty weights from real Spotify skips.

Data: the public mini sample of Spotify's Music Streaming Sessions Dataset
(10,000 sessions, 167,880 plays, skip labels + audio features). Track ids are
anonymised, so it cannot be joined to the catalogue; we learn *how much* the
content signals matter and transfer the ratios.

For every play at position p >= 2 we use only the earlier plays of the same
session and ask: does the user skip this track (skip_2, the challenge label)?

  like_all       cos(track, mean of earlier tracks played to the end)
  like_recent    same, last 3 positions only (short-term session profile)
  skip_very / skip_brief / skip_late
                 max cos(track, earlier track skipped at that level)
  context        previous track skipped, position, hour, shuffle, premium, context type

Logistic regression on content + context gives
  lambda_level = coef(skip_level) / -coef(like_all)
i.e. the LAMBDA x severity of recommend.py, learned from data.

Usage: python learn_weights.py   (downloads ~57 MB on first run, ~1 min)
"""
import json
import os
import urllib.request

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, normalize

MIRROR = "https://raw.githubusercontent.com/MatejBevec/spotify-listening-modes/HEAD/mssd/"
DIR = os.path.join(os.path.dirname(__file__), "data", "mssd")
AUDIO = ["acousticness", "beat_strength", "bounciness", "danceability", "dyn_range_mean",
         "energy", "flatness", "instrumentalness", "liveness", "loudness", "mechanism",
         "organism", "speechiness", "tempo", "valence"] + [f"acoustic_vector_{i}" for i in range(8)]
SKIP_LEVELS = ["skip_very", "skip_brief", "skip_late"]
CONTENT = ["like_all"] + SKIP_LEVELS
HAS = ["has_like"] + [f"has_{k}" for k in SKIP_LEVELS]  # "no such earlier track" flags
CONTEXT = HAS + ["prev_skip", "position", "hour_sin", "hour_cos", "shuffle", "premium"]
RECENT = 3


def load():
    os.makedirs(DIR, exist_ok=True)
    for f in ["log_mini.csv", "tf_mini.csv"]:
        if not os.path.exists(os.path.join(DIR, f)):
            print("downloading", f)
            urllib.request.urlretrieve(MIRROR + f, os.path.join(DIR, f))
    log = pd.read_csv(os.path.join(DIR, "log_mini.csv"))
    tf = pd.read_csv(os.path.join(DIR, "tf_mini.csv")).set_index("track_id")
    return log, tf


def skip_level(r):
    """0 = played to the end, 1 = skipped late, 2 = briefly, 3 = very briefly."""
    return np.select([r.skip_1, r.skip_2, r.skip_3], [3, 2, 1], 0)


def build_rows(log, tf):
    V = normalize(StandardScaler().fit_transform(tf[AUDIO]))
    row_of = {t: i for i, t in enumerate(tf.index)}
    log = log.sort_values(["session_id", "session_position"]).reset_index(drop=True)
    log["level"] = skip_level(log)
    out = []
    for sid, s in log.groupby("session_id", sort=False):
        X = V[[row_of[t] for t in s.track_id_clean]]
        lv, pos = s.level.values, np.arange(len(s))
        for p in range(1, len(s)):
            sims = X[:p] @ X[p]
            done = lv[:p] == 0
            rec = done & (pos[:p] >= p - RECENT)
            prof = X[:p][done].mean(0) if done.any() else None
            rprof = X[:p][rec].mean(0) if rec.any() else None
            feat = {
                "like_all": float(prof @ X[p] / np.linalg.norm(prof)) if prof is not None else 0.0,
                "like_recent": float(rprof @ X[p] / np.linalg.norm(rprof)) if rprof is not None else 0.0,
            }
            flags = [float(done.any())]
            for name, level in zip(SKIP_LEVELS, [3, 2, 1]):
                m = lv[:p] == level
                feat[name] = float(sims[m].max()) if m.any() else 0.0
                flags.append(float(m.any()))
            feat.update(zip(HAS, flags))
            feat["prev_skip"] = float(lv[p - 1] >= 2)
            out.append((sid, p, *feat.values(), int(lv[p] >= 2)))
    cols = ["session_id", "p", "like_all", "like_recent", *SKIP_LEVELS, *HAS, "prev_skip", "y"]
    rows = pd.DataFrame(out, columns=cols)
    ctx = log.groupby("session_id", sort=False).apply(lambda s: s.iloc[1:], include_groups=False)
    ctx = ctx.reset_index(drop=True)
    rows["position"] = ctx.session_position.values
    rows["hour_sin"] = np.sin(2 * np.pi * ctx.hour_of_day.values / 24)
    rows["hour_cos"] = np.cos(2 * np.pi * ctx.hour_of_day.values / 24)
    rows["shuffle"] = ctx.hist_user_behavior_is_shuffle.astype(float).values
    rows["premium"] = ctx.premium.astype(float).values
    return pd.concat([rows, pd.get_dummies(ctx.context_type, prefix="ctx").astype(float)], axis=1)


def fit(rows):
    ctx_cols = CONTEXT + [c for c in rows if c.startswith("ctx_")]
    tr, te = next(GroupShuffleSplit(test_size=0.2, random_state=0).split(rows, groups=rows.session_id))
    tr, te = rows.iloc[tr], rows.iloc[te]
    models = {
        "previous track skipped (baseline)": (["prev_skip"], "lr"),
        "content only": (CONTENT + HAS, "lr"),
        "content + context": (CONTENT + ctx_cols, "lr"),
        "+ short-term session profile": (CONTENT + ["like_recent"] + ctx_cols, "lr"),
        "gradient boosting, no short-term profile": (CONTENT + ctx_cols, "gb"),
        "gradient boosting, all features": (CONTENT + ["like_recent"] + ctx_cols, "gb"),
    }
    res, coefs = [], {}
    for name, (cols, kind) in models.items():
        m = (LogisticRegression(max_iter=2000) if kind == "lr"
             else HistGradientBoostingClassifier(random_state=0))
        pipe = make_pipeline(StandardScaler(), m) if kind == "lr" else m
        pipe.fit(tr[cols], tr.y)
        p = pipe.predict_proba(te[cols])[:, 1]
        res.append((name, roc_auc_score(te.y, p), accuracy_score(te.y, p > 0.5)))
        if kind == "lr":
            sc = pipe[0].scale_  # coefficients back on the raw cosine scale
            coefs[name] = dict(zip(cols, pipe[-1].coef_[0] / sc))
    return pd.DataFrame(res, columns=["model", "AUC", "accuracy"]).set_index("model").round(3), coefs


def bootstrap_lambda(rows, n=30, seed=0):
    """Resample whole sessions; 90% interval of each learned lambda."""
    cols = CONTENT + CONTEXT + [c for c in rows if c.startswith("ctx_")]
    rng, sids = np.random.default_rng(seed), rows.session_id.unique()
    by = {s: g for s, g in rows.groupby("session_id")}
    out = []
    for _ in range(n):
        b = pd.concat([by[s] for s in rng.choice(sids, len(sids))])
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000)).fit(b[cols], b.y)
        c = dict(zip(cols, pipe[-1].coef_[0] / pipe[0].scale_))
        out.append({k: c[k] / -c["like_all"] for k in SKIP_LEVELS})
    return pd.DataFrame(out).quantile([0.05, 0.5, 0.95]).round(3)


if __name__ == "__main__":
    log, tf = load()
    rows = build_rows(log, tf)
    print(f"{len(rows):,} plays, skip rate {rows.y.mean():.3f}\n")
    table, coefs = fit(rows)
    print(table.to_string(), "\n")
    c = coefs["content + context"]
    lam = {k: c[k] / -c["like_all"] for k in SKIP_LEVELS}
    print("raw-scale coefficients (content + context):")
    print({k: round(v, 3) for k, v in c.items() if k in CONTENT})
    print("learned lambda per skip level:", {k: round(v, 3) for k, v in lam.items()})
    r = coefs["+ short-term session profile"]
    print("with short-term profile: like_all", round(r["like_all"], 3),
          "like_recent", round(r["like_recent"], 3))
    ci = bootstrap_lambda(rows)
    print("bootstrap 5% / 50% / 95%:")
    print(ci.to_string())
    later = (lam["skip_brief"] + lam["skip_late"]) / 2 / lam["skip_very"]
    print("later-skip ratio (mean of brief, late) / very:", round(later, 3))
    json.dump({"lambda": {k: round(v, 4) for k, v in lam.items()},
               "lambda_ci90": {k: [ci[k].iloc[0], ci[k].iloc[2]] for k in SKIP_LEVELS},
               "LAMBDA": round(lam["skip_very"], 2), "LATER_SKIP_RATIO": round(later, 2),
               "metrics": table.reset_index().to_dict("records")},
              open("learned_weights.json", "w"), indent=2)
