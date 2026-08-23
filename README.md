# World Cup Match Outcome Predictor

A neural network that estimates how many goals each side would score in an international
football match, then simulates the match tens of thousands of times to turn that into
win, draw and loss probabilities. It is a learning project about feature engineering and
probabilistic modelling, not a betting tool.

## What it does

Run the script and it loads the spreadsheet, trains or loads the model, then sits at a
prompt. Type two country names and it prints their Elo ratings, the expected goals for
each side, the most likely scoreline, the win/draw/loss split and the five most probable
scorelines. Names are matched with `difflib`, so "brasil" finds Brazil.

`Advanced_WorldCup_Stats_2014_2026.xlsx` holds 4,196 matches between 205 national teams,
dated January 2014 to June 2026. Each row has the two teams, goals, expected goals, shots
on target, possession, the tournament and whether the venue was neutral.

## How it works

The interesting part is not the network, it is what gets fed into it. The script walks
the matches in date order and builds three things as it goes:

- An Elo rating per team. The K factor scales with how important the tournament is (60
  for a World Cup game, 10 for a friendly) and with the goal margin, so a 4-0 in a World
  Cup moves the ratings far more than a 1-0 friendly.
- Recent form over each team's last 10 matches, exponentially weighted so last month
  counts for more than last year.
- Head to head history over the last 8 meetings, oriented so the same pairing reads the
  same way round every time.

Because that pass is chronological, a match's features only ever contain information
that existed before it was played.

Every team then gets two embeddings, one for attack and one for defence, and every
confederation gets one more. Those join the numeric features, get projected into a home
stream and an away stream that gate each other, and pass through three residual blocks
to two softplus heads.

The two numbers that come out are Poisson rates, not scores. Training maximises the
Poisson likelihood of the goals actually scored, weighted by tournament tier, so the
model is asked how often a team scores rather than what the final score was. Prediction
draws 50,000 Poisson samples per side and counts outcomes, alongside an analytic score
matrix with a correction for low scores, since independent Poissons underrate 0-0 and 1-1.

## Running it

```bash
pip install torch numpy pandas openpyxl
python PREDICTOR_FINAL.py
```

No weights ship with the repo, so the first run trains from scratch: up to 2000 epochs
with early stopping, a chronological 90/10 split, AdamW with cosine annealing warm
restarts. On a CPU that takes a while. It saves `worldcup_model.pt`, and later runs load it.

## Known limitations

- There is no accuracy or calibration check anywhere. Validation loss is Poisson negative
  log likelihood, which tells you the fit improved, not whether a stated 62% actually
  happens 62% of the time. That is the main thing missing.
- Inference refits the feature scaler over all 4,196 rows, while the saved model trained
  against a scaler fit on the first 90%. A loaded model therefore sees inputs scaled a
  little differently from the ones it learned on.
- Home advantage comes from a hardcoded list of the 2026 hosts. Everything else is
  treated as neutral, and squad or injury information is not modelled at all.
- The layer I named cross attention is a sigmoid gate between the two streams rather than
  real scaled dot-product attention.

## Licence

This project is released under the MIT Licence.
