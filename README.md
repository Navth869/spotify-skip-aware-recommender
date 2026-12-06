# Skip-aware Spotify recommender

Content-based music recommender that learns from two signals in a listening history:

- **Loops and full plays**: songs played to the end, weighted by how often and how recently (a song looped 5 times today counts about 5x). These form the "liked" profile.
- **Skips**: songs stopped in under 30 s (or flagged `skipped` by Spotify). Candidates that resemble any skipped song are pushed down.

```
score(song) = cos(song, liked profile) - LAMBDA * max cos(song, skipped song)
```

Inspired by the [GeeksforGeeks music recommendation tutorial](https://www.geeksforgeeks.org/machine-learning/music-recommendation-system-using-machine-learning/), which uses TF-IDF on genre + artist + title and cosine similarity to one seed song. This project keeps the cosine-similarity idea but adds skip penalties, play-count/recency weighting, and separate feature blocks.

## Data

[Spotify Tracks Dataset](https://huggingface.co/datasets/maharshipandya/spotify-tracks-dataset) (114,000 rows, 114 genres, ~89,700 unique tracks after merging duplicates). Downloaded automatically on first run into `data/` (kept out of git). The tutorial's TCC CEDS dataset has lyric topics but only English songs and no Spotify IDs, so it cannot match a real Spotify history.

## Features

| Block | What it captures | How |
|---|---|---|
| type | song type / genre | one-hot over all genres a track is tagged with |
| language | language | genre label (cantopop -> Cantonese, k-pop -> Korean, ...) overridden by script in the title (Hangul, kana) |
| theme | theme / mood | TF-IDF of title + album words, plus a mood quadrant (happy / calm / angry / sad) from valence and energy |
| sound | sonic style | standardised danceability, energy, loudness, speechiness, acousticness, instrumentalness, liveness, valence, tempo |

Each block is L2-normalised, weighted (`WEIGHTS` in `features.py`) and concatenated, so no block dominates just because it has more columns.

## Run

```bash
pip install -r requirements.txt
python recommend.py                       # demo: loops 3 cantopop songs, skips k-pop and EDM
python recommend.py --history Streaming_History_Audio_*.json   # your own Spotify data
python evaluate.py                        # offline check, ~1 min
```

Your own history: request "Extended streaming history" at Spotify > Account > Privacy settings. The loader reads `spotify_track_uri`, `ts`, `ms_played` and `skipped`; only tracks present in the catalogue are used.

Demo output (top 10, full log in `demo_output.txt`): all Cantopop, Cantonese, with `skip_sim` below 0.09, e.g. Roman Tam, Juno Mak, my little airport, Alan Tam, Denise Ho.

## Evaluation

No public dataset pairs Spotify skips with audio features, so `evaluate.py` simulates 150 listeners per scenario. Each has a hidden liked genre L and disliked genre S: 3 songs from L looped 5x, 5 more played once, 8 songs from S skipped, 4 random songs as noise.

- hit@10: share of the 10 recommendations in L (higher is better)
- skip@10: share in S, i.e. likely skips (lower is better)

| Method | Random pairs hit@10 | Random pairs skip@10 | Near-miss pairs hit@10 | Near-miss pairs skip@10 |
|---|---|---|---|---|
| GfG tutorial (TF-IDF, one seed song) | 0.747 | 0.009 | 0.722 | 0.066 |
| Ours, no skip penalty | 1.000 | 0.009 | 1.000 | 0.007 |
| Ours | 0.997 | **0.000** | 1.000 | **0.000** |
| Ours, genre block off | 0.266 | 0.009 | 0.801 | 0.013 |

Near-miss pairs are genres that sound alike but differ in language (cantopop vs mandopop, j-pop vs k-pop, spanish vs brazil, french vs german). Here the tutorial recommends a disliked-genre song 6.6% of the time; the skip penalty removes these.

### Read this before trusting the numbers

- **The test is partly circular.** Genre is both a feature and the ground truth, so the 1.000 rows mostly show that the code does what it is designed to do. The "genre block off" row is the fairer measure: from language, theme and sound alone the model finds the liked genre 80% of the time when language separates the genres, but only 27% for random genre pairs, because many genres (e.g. rock vs alt-rock) share language and sound.
- **Simulated users are tidier than real ones.** Real skips are noisy (skipping a song you like because you heard it this morning). A real Spotify export is the proper test.
- **Language is inferred, not labelled.** It comes from genre tags and title script, and the dataset's tags are noisy (some Hindi songs are tagged k-pop). Mandarin vs Cantonese can only be told apart by tag.
- **Theme is a proxy.** The dataset has no lyrics, so theme = title/album words + mood quadrant, not real lyric topics.
- LAMBDA = 1, half-life = 14 days and the 30 s skip cut-off are reasonable defaults, not tuned.

## Files

- `features.py`: load catalogue, infer language and mood, build feature matrix
- `recommend.py`: history -> liked/skipped signals -> scores; CLI and Spotify export loader
- `evaluate.py`: simulated-listener comparison; output in `results.txt`
