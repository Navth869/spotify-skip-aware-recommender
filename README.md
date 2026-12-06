# Skip-aware Spotify recommender

Content-based music recommender that learns from two signals in a listening history:

- **Loops and full plays**: songs played to the end, weighted by how often and how recently (a song looped 5 times today counts about 5x). These form the "liked" profile.
- **Skips**: songs stopped in under 30 s (or flagged `skipped` by Spotify). Candidates that resemble any skipped song are pushed down.
- **Graded skips**: the penalty is `1 - share of the song played`. A skip at 3 s of a 200 s song counts 0.98 ("not this"); a skip at 2:50 counts 0.15 ("enough for now"). Only early skips (under half played) cancel the same-singer bonus.
- **Less like this**: an explicit "not for me" action, separate from skip. Weight 1.5 (stronger than any skip), never expires, overrides the Liked Songs rule, takes the song out of the liked profile and removes the bonus for its artists. Works on history (`--less-like-this`) and live in random play (`Shuffle.less_like_this`).

- **Liked Songs skips**: a song saved in your Liked Songs that you skip is probably a mood mismatch, not a dislike. It gets a 0.3 penalty instead of 1, it stays in the liked profile, and the penalty resets 7 days after the skip.
- **Same singer**: artists you played get a +0.1 bonus unless you skipped one of their songs in the last 30 days. At most 3 songs per artist in a top-10 list.

```
score(song) = cos(song, liked profile) - LAMBDA * max_j w_j * cos(song, skipped song j) + artist bonus
```

w_j = severity for a normal skip, 0.3 x severity for a Liked Songs skip in the last 7 days, 1.5 for less like this. Severity = 1 - ms_played / duration (mean over that song's skips).

### Random play mode

`Shuffle` draws at random from the best 200 songs, weighted by score (softmax, temperature 0.05). When you skip, the song leaves the queue, its graded penalty is applied once (`skip(i, ms_played)`), and the rest are re-scored before the next draw. `less_like_this(i)` does the same with weight 1.5 and drops that artist's bonus.

Inspired by the [GeeksforGeeks music recommendation tutorial](https://www.geeksforgeeks.org/machine-learning/music-recommendation-system-using-machine-learning/), which uses TF-IDF on genre + artist + title and cosine similarity to one seed song. This project keeps the cosine-similarity idea but adds skip penalties, play-count/recency weighting, and separate feature blocks.

## Data

[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (114,000 rows, 114 genres, ~89,700 unique tracks after merging duplicates). Downloaded automatically on first run into `data/` (kept out of git). The tutorial's TCC CEDS dataset has lyric topics but only English songs and no Spotify IDs, so it cannot match a real Spotify history.

## Features

| Block | What it captures | How |
|---|---|---|
| type | song type / genre | one-hot over all genres a track is tagged with |
| language | language | the genre tag (cantopop -> Cantonese, k-pop -> Korean, ...). Title script (Hangul, kana, Chinese characters) is used only when no tag gives a language: 224 tracks |
| feeling | theme / feeling | mood-type genre tags first (sad, romance, sleep, party, metal...). Otherwise from rhythm and valence: arousal = 0.5 energy + 0.3 danceability + 0.2 tempo/180, split into energetic, happy, calm, intense, sad |
| sound | sonic style | standardised danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo |

Each block is L2-normalised, weighted (`WEIGHTS` in `features.py`) and concatenated, so no block dominates just because it has more columns.

## Run

```bash
pip install -r requirements.txt
python recommend.py                       # demo: loops 3 cantopop songs, skips k-pop and EDM
python recommend.py --shuffle             # random play demo: today's mood is sad, skip anything else
python recommend.py --history Streaming_History_Audio_*.json --library YourLibrary.json
python recommend.py --less-like-this spotify:track:<id> ...   # add "not for me" songs
python tests.py                           # graded skips, less like this, Liked Songs, same-singer rules
python evaluate.py                        # offline check, ~3 min
```

Your own history: request "Extended streaming history" at Spotify > Account > Privacy settings. The loader reads `spotify_track_uri`, `ts`, `ms_played` and `skipped`; `YourLibrary.json` (same export) gives the Liked Songs list. Only tracks present in the catalogue are used.

Demo output in `demo_output.txt` (top 10: all Cantonese Cantopop, at most 3 by my little airport) and `demo_shuffle.txt` (random play: after skips of a happy and an intense song, the following picks are almost all sad).

## Evaluation

No public dataset pairs Spotify skips with audio features, so `evaluate.py` simulates 150 listeners per scenario. Each has a hidden liked genre L and disliked genre S: 3 songs from L looped 5x, 5 more played once, 8 songs from S skipped, 4 random songs as noise.

- hit@10: share of the 10 recommendations in L (higher is better)
- skip@10: share in S, i.e. likely skips (lower is better)

| Method | Random pairs hit@10 | Random pairs skip@10 | Near-miss pairs hit@10 | Near-miss pairs skip@10 |
|---|---|---|---|---|
| GfG tutorial (TF-IDF, one seed song) | 0.747 | 0.009 | 0.722 | 0.066 |
| Ours, no skip penalty | 1.000 | 0.005 | 1.000 | 0.009 |
| Ours | 0.999 | **0.001** | 0.999 | **0.000** |
| Ours, genre block off | 0.607 | 0.007 | 0.865 | 0.023 |

Near-miss pairs are genres that sound alike but differ in language (cantopop vs mandopop, j-pop vs k-pop, spanish vs brazil, french vs german). Here the tutorial recommends a disliked-genre song 6.6% of the time; the skip penalty removes these.

Graded skips and less like this: 150 listeners whose history also has 4 liked-genre songs skipped at 85% played (tired, not a dislike), and 2 disliked-genre songs given either an instant skip or less like this.

| Skip handling | hit@10 | skip@10 |
|---|---|---|
| Binary (every skip = 1) | 0.633 | 0.001 |
| Graded | **1.000** | 0.000 |
| Graded + less like this instead of 2 skips | 0.998 | 0.000 |

With binary skips, the late skips push the listener's own favourite genre down; grading fixes this. Less like this shows no measurable gain here because 2 instant skips already remove the disliked genre; its value is as a deliberate control that a casual skip never triggers.

Random play: 100 listeners, 20 plays each. Today's feeling is drawn from the liked genre; the listener skips any song with a different feeling.

| Queue | Skip rate |
|---|---|
| Static (skips ignored) | 0.498 |
| Re-scored after each skip | **0.232** |

### Read this before trusting the numbers

- **The test is partly circular.** Genre is both a feature and the ground truth, so the 1.000 rows mostly show that the code does what it is designed to do. The "genre block off" row is the fairer measure: from language, feeling and sound alone the model finds the liked genre 87% of the time when language separates the genres and 61% for random pairs. Part of the rise from the first version (27% to 61%) is because feeling now comes partly from genre tags, so some genre information leaks back in.
- **Simulated users are tidier than real ones.** Real skips are noisy (skipping a song you like because you heard it this morning). A real Spotify export is the proper test.
- **Language comes from the tag.** Tags are trusted over title script; only 5 tracks changed. The tags themselves are noisy (some Hindi songs are tagged k-pop), and no rule on this dataset can fix a wrong tag.
- **Feeling is a proxy.** No lyrics, so feeling = genre tag or rhythm + valence, not what the song is about. A slow, sad-sounding love song may be labelled sad, not romantic.
- **The random-play test is generous.** The simulated listener skips by exactly the feeling label the model uses. Real moods are fuzzier.
- **Graded skips need the song length.** Spotify's export has no duration, so it is looked up in the catalogue; a song with unknown length counts as a full skip.
- LAMBDA = 1, less like this 1.5, half-life 14 days, 30 s skip cut-off, Liked Songs weight 0.3 / 7-day reset, artist bonus 0.1 / 30-day window are reasonable defaults, not tuned. The artist bonus is deliberately smaller than a typical skip penalty, so a singer whose style you keep skipping is not pushed back.

## Files

- `features.py`: load catalogue, language and feeling labels, feature matrix
- `recommend.py`: history -> liked/skipped signals -> `Scorer`; `Shuffle` random play; CLI and Spotify export loaders
- `tests.py`: graded skips, less like this, Liked Songs penalty and reset, same-singer window
- `evaluate.py`: simulated-listener comparisons; output in `results.txt`
