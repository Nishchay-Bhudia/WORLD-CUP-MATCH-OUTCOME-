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

Each match record includes:

* Match date
* Home and away teams
* Goals scored
* Expected goals 
* Shots on target
* Possession statistics
* Tournament information
* Venue information

The dataset is processed chronologically to prevent future information leaking into historical predictions.

---

## Feature Engineering

The model generates features from several sources:

### Elo Ratings

Dynamic Elo ratings are maintained for every team and updated after each match. More important tournaments have a greater influence on rating changes.

### Recent Form

Recent performances are calculated using a decay weighted rolling window of the last 10 matches.

Metrics include:

* Goals scored
* Goals conceded
* Expected goals
* Expected goals conceded
* Shots on target
* Shots on target conceded
* Possession of the ball

### Head to Head Statistics

Historical meetings between teams are tracked and summarised using:

* Average goals scored
* Average goals conceded
* Average expected goals
* Number of previous meetings 

### Confederation Information

Teams are grouped by football confederation:

* UEFA - europe
* CONMEBOL - south america
* CONCACAF - north ameria
* CAF - africa
* AFC - asia
* OFC - oceania

---

## Model Architecture

The prediction engine uses a deep neural network built with PyTorch.

Components include:

### Team Embeddings

Separate attack and defence embeddings are learned for every team.

### Confederation Embeddings

Each confederation receives its own learned representation.

### Cross Attention Layer

Home and away team representations interact through a cross attention mechanism , allowing the model to learn matchup specific relationships.

### Residual Network - prevents degrading 

Several residual blocks process the combined feature representation and improve learning stability.

### Goal Prediction Heads

Two independent output heads estimate expected goals for :

* Home team
* Away team

The outputs are constrained to positive values and also interpreted as Poisson goal expectations.

---

## Training

The model is trained using a weighted Poisson negative log likelihood objective.

Training includes:

* AdamW optimisation
* Learning rate scheduling
* Gradient clipping
* Validation loss tracking
* Early stopping - max epochs

Match importance is incorporated through tournament tier weighting.

---

## Prediction Pipeline

For each matchup:

1. Current team ratings and form are reconstructed
2. Features are passed through the neural network
3. Expected goals are generated for both teams
4. 50,000 Monte Carlo simulations are performed
5. Match outcome probabilities are calculated
6. Most likely scorelines are identified

A Dixon Coles adjustment is also applied to improve low scoring probability estimates.

---

## Example Output

The predictor provides:

* Expected goals for both teams
* Win probability
* Draw probability
* Loss probability
* Most likely scoreline
* Top scoring outcomes
* Elo comparison
* Head to head information
* Venue context

---

## Requirements

```bash
pip install torch pandas numpy openpyxl
```
---

## Usage

Place the dataset file in the project directory:

```text
Advanced_WorldCup_Stats_2014_2026.xlsx
```

Run the script:

```bash
python main.py
```

If a trained model already exists it will be loaded automatically.

Otherwise a new model will be trained and saved for future use.

When prompted, enter two team names to generate a prediction.

```text
Team 1: England
Team 2: Brazil
```

Type `exit` at any prompt to quit.

---

## Project Structure

```text
.
├── main.py
├── Advanced_WorldCup_Stats_2014_2026.xlsx
├── worldcup_model.pt
└── README.md
```

## Notes

This project is intended for football analytics and machine learning experimentation.

Prediction accuracy depends on data quality, historical coverage, and the availability of recent match information.

Results should be treated as probabilistic estimates rather than guaranteed outcomes.

## Licence

This project is released under the MIT Licence.
