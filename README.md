# Skip-aware Spotify recommender

Content-based music recommender that learns from what you loop and what you skip. Inspired by the [GeeksforGeeks music recommendation tutorial](https://www.geeksforgeeks.org/machine-learning/music-recommendation-system-using-machine-learning/) (TF-IDF on genre + artist + title, cosine similarity to one seed song); this project keeps cosine similarity but adds skip penalties learned from real Spotify skips, play-count/recency weighting, diversity re-ranking and an adaptive random-play mode.

## How it scores

```
score(song) = cos(song, liked profile) - LAMBDA * max_j w_j * cos(song, skipped song j) + artist bonus
```

| Signal | Rule |
|---|---|
| Loops and full plays | Liked profile = recency-weighted centroid (half-life 14 days); a song looped 5 times counts 5x |
| Skip | Under 30 s or flagged `skipped`. **LAMBDA = 0.6, learned** from real skips (see below) |
| Graded skip | w = 1 for a skip under 30 s, **0.3 for any later skip (learned)** |
| Liked Songs skip | Probably a mood mismatch: w x 0.3, song stays in the liked profile, penalty resets after 7 days |
| Less like this | Explicit "not for me": w = 1.5, never expires, removes the song from the liked profile and its artists' bonus |
| Same singer | +0.1 for artists you played, unless you skipped one of their songs under 30 s in the last 30 days |
| Diversity | Top 10 re-ranked by maximal marginal relevance: each pick maximises `0.8 x score - 0.2 x max sim(already picked)`; max 3 songs per artist |

### Random play mode

`Shuffle` draws at random from the best 200 songs, weighted by score (softmax, temperature 0.05). A skip removes the song, applies its graded penalty once and re-scores; a song played to the end joins the liked profile. `--explore 0.1` (discovery mode) takes 10% of picks from ranks 200-2000, songs a bit outside your usual taste; off by default, see the trade-off below.

## Data

- Catalogue: [Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset), 114,000 rows, 114 genres, 89,740 unique tracks. Downloaded on first run into `data/` (kept out of git).
- Real skips: the public mini sample of Spotify's [Music Streaming Sessions Dataset](https://arxiv.org/html/1901.09851) (10,000 sessions, 167,880 plays, four skip levels, audio features), used by the [WSDM Cup 2019 skip-prediction challenge](https://www.aicrowd.com/challenges/spotify-sequential-skip-prediction-challenge-old). Downloaded by `learn_weights.py` from a GitHub mirror; research use only, kept out of git.

## Features

| Block | What it captures | How |
|---|---|---|
| type | song type / genre | one-hot over all genres a track is tagged with |
| language | language | the genre tag (cantopop -> Cantonese, k-pop -> Korean, ...). Title script is used only when no tag gives a language: 224 tracks |
| feeling | theme / feeling | mood-type genre tags first (sad, romance, sleep, party, metal...). Otherwise arousal = 0.5 energy + 0.3 danceability + 0.2 tempo/180 with valence, split into energetic, happy, calm, intense, sad |
| sound | sonic style | standardised danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo |

Each block is L2-normalised, weighted (`WEIGHTS` in `features.py`) and concatenated.

## Run

```bash
pip install -r requirements.txt
python recommend.py                       # demo: loops 3 cantopop songs, skips k-pop and EDM
python recommend.py --shuffle             # random play: today's mood is sad, skip anything else
python recommend.py --shuffle --explore 0.1
python recommend.py --history Streaming_History_Audio_*.json --library YourLibrary.json
python recommend.py --less-like-this spotify:track:<id> ...
python learn_weights.py                   # learn LAMBDA and skip grading from real skips, ~1 min
python tests.py
python evaluate.py                        # simulated-listener checks, ~10 min
```

Your own history: request "Extended streaming history" at Spotify > Account > Privacy settings. The loader reads `spotify_track_uri`, `ts`, `ms_played` and `skipped`; `YourLibrary.json` gives the Liked Songs list.

## Learned weights (real Spotify skips)

`learn_weights.py` predicts whether each play in a session is skipped (`skip_2`, the challenge label) from the plays before it: similarity to the session's played-through tracks, max similarity to earlier skips at each level, and context (previous track skipped, position, hour, shuffle, premium, context type). Split by session, 80/20.

| Model | AUC | Accuracy |
|---|---|---|
| Previous track skipped (baseline) | 0.734 | 0.735 |
| Content only | 0.697 | 0.650 |
| Content + context (logistic) | 0.774 | 0.736 |
| + short-term session profile | 0.777 | 0.736 |
| Gradient boosting, no short-term profile | 0.800 | 0.740 |
| Gradient boosting, all features | 0.805 | 0.745 |

The logistic coefficients map straight onto the scoring rule: `lambda_level = coef(skip_level) / -coef(liked similarity)`. Bootstrap over sessions (30 resamples, 90% interval):

| Earlier skip | Learned lambda | 90% interval |
|---|---|---|
| Very brief | 0.60 | 0.53-0.65 |
| Brief | 0.12 | 0.10-0.19 |
| Late (most of the track played) | 0.25 | 0.18-0.29 |

So the skip penalty was too strong at 1.0 (now 0.6), and grading is a **step, not a slope**: a very brief skip carries about 3x the signal of any later skip, and a late skip is not weaker than a brief one. The previous rule (`1 - share played`) is replaced by 1 / 0.3 (`LATER_SKIP_RATIO`, mean of brief and late over very brief). Spotify does not publish the "very brief" cut-off, so it is mapped to the existing 30 s.

## Simulated evaluation

`evaluate.py` simulates listeners with a hidden liked genre L and disliked genre S: 3 songs from L looped 5x, 5 more played once, 8 songs from S skipped, 4 random songs as noise. hit@10 = share of the top 10 in L, skip@10 = share in S.

| Method | Random pairs hit@10 | Random pairs skip@10 | Near-miss pairs hit@10 | Near-miss pairs skip@10 |
|---|---|---|---|---|
| GfG tutorial (TF-IDF, one seed song) | 0.747 | 0.009 | 0.722 | 0.066 |
| Ours, no skip penalty | 1.000 | 0.005 | 1.000 | 0.010 |
| Ours, hand-set LAMBDA = 1 | 0.995 | 0.001 | 0.996 | 0.000 |
| Ours, learned LAMBDA = 0.6 | 0.999 | 0.002 | 0.999 | 0.000 |
| Ours, genre block off | 0.753 | 0.005 | 0.905 | 0.026 |

Near-miss pairs sound alike but differ in language (cantopop vs mandopop, j-pop vs k-pop, spanish vs brazil, french vs german).

**Graded skips and less like this** (4 liked-genre songs skipped at 85% played, 2 disliked songs given an instant skip or less like this):

| Skip handling | hit@10 | skip@10 |
|---|---|---|
| Binary (every skip = 1) | 0.946 | 0.000 |
| Graded (learned step) | **1.000** | 0.000 |
| Graded + less like this | 0.999 | 0.000 |

**Diversity re-ranking** (100 listeners; list diversity = 1 - mean pairwise cosine of the top 10):

| DIVERSITY | hit@10 | List diversity | Artists | Feelings |
|---|---|---|---|---|
| 1.0 (off) | 0.998 | 0.107 | 6.36 | 1.37 |
| 0.9 | 0.999 | 0.120 | 6.41 | 1.44 |
| **0.8 (default)** | 0.998 | 0.139 | 6.57 | 1.64 |
| 0.7 | 0.995 | 0.177 | 6.56 | 1.90 |
| 0.6 | 0.986 | 0.230 | 6.81 | 2.21 |

0.8 makes the list 30% more varied at no cost in hit@10; 0.7 is a reasonable choice if you want more variety.

**Random play** (100 listeners, 20 plays; the listener skips any song not matching today's feeling):

| Queue | Skip rate |
|---|---|
| Static (skips ignored) | 0.490 |
| Re-scored after each song | **0.232** |

**Exploration** (100 listeners, 30 plays; the listener also likes a nearby genre absent from the history, plays L or that genre, skips everything else):

| EXPLORE | Skip rate | Hidden-genre songs found |
|---|---|---|
| 0.0 | 0.005 | 0.08 |
| 0.1 | 0.063 | 0.26 |
| 0.2 | 0.125 | 0.43 |

Exploration works but is expensive: at 0.1 each extra discovery costs about 10 extra skips in a 30-song session. That is why it is opt-in (`--explore`) rather than on by default.

## Session + long-term profiles: not built

Separating a short-term session profile from the long-term one was the third candidate. On real skips it adds **+0.003 AUC** (logistic) and **+0.005** (gradient boosting). The session data has no user ids across sessions, so the mixing weight between the two profiles cannot be tuned on real data, and random play already adapts within a session (re-scoring after skips, completed songs joining the profile). Low gain, untunable extra parameter: not worth it now. Worth revisiting with a long personal export.

## Read this before trusting the numbers

- **The simulation is partly circular.** Genre is both a feature and the ground truth. The "genre block off" row is the fairer measure (75% random pairs, 91% near-miss pairs); feeling is partly derived from genre tags, so some genre information leaks back in.
- **Learned weights come from a different feature space.** The real-skip data has anonymised track ids and only audio features (no genre or language), so the LAMBDA and grading ratios are learned on sound similarity and transferred. The ratios are the useful part, not the absolute numbers.
- **The mini sample is small and from one day in 2018** (10,000 sessions). The full dataset (160 million sessions) needs an AIcrowd login.
- **Simulated users are tidier than real ones**; the random-play and exploration tests use the exact labels the model uses. A real Spotify export is the proper test.
- **Language comes from the tag.** Some tags are wrong (Hindi songs tagged k-pop); no rule on this dataset can fix that.
- **Feeling is a proxy.** No lyrics, so feeling = genre tag or rhythm + valence.
- Less like this 1.5, half-life 14 days, Liked Songs 0.3 / 7-day reset, artist bonus 0.1 / 30-day window and DIVERSITY 0.8 are set by hand; LAMBDA and LATER_SKIP_RATIO are learned.

## Files

- `features.py`: catalogue, language and feeling labels, feature matrix
- `recommend.py`: history -> liked/skipped signals -> `Scorer` (MMR top-k); `Shuffle` random play with exploration; CLI and Spotify export loaders
- `learn_weights.py`: skip prediction on real Spotify sessions; writes `learned_weights.json`
- `tests.py`: graded skips, less like this, Liked Songs reset, same-singer window, play updates
- `evaluate.py`: simulated-listener comparisons; output in `results.txt`
