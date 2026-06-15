# World Cup Match Predictor

---
## Overview

This project is a World Cup match outcome prediction system trained on over 3000 past international matches. It uses structured statistical features combined with a neural network to estimate expected goals for both teams and simulate match outcomes.


It is designed for research and analysis rather than live betting or external data feeds. 

---

## Key Features

* Residual neural network with cross attention between team representations
* Elo rating system with tournament specific weighting
* Head to head historical performance modelling
* Decay weighted recent form over a 10 match window
* Confederation based team encoding
* Tournament importance scaling across different competition levels
* Weighted likelihood training using Poisson goal modelling
* Chronological train validation split
* Monte Carlo simulation using 50,000 samples for stable probabilities
* Expected goals output with scoreline probability distribution

---

## Dataset

The model was trained on over 3000 historical international football matches.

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

