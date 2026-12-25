# Fixture Congestion and Injury Risk in the Premier League

This project tests whether short rest between matches, and a heavy recent match load, are associated with a higher risk of injury in Premier League players. It combines injury spells scraped from Transfermarkt with match and minutes data from the transfermarkt-datasets project, and models the 14-day injury risk after each match with Cox proportional hazards regression.

Team: Mehul Pramanik, Debarun Basak

## Key findings

Main analysis (all competitions counted toward congestion), 28,010 player-match rows, 948 injury events:

| Exposure | Hazard ratio (95% CI) | p |
|---|---|---|
| Short rest (under 4 days) | 1.53 (1.31 to 1.78) | < 0.001 |
| Matches in the prior 14 days (per match) | 1.19 (1.12 to 1.26) | < 0.001 |
| Short rest, muscle injuries only | 1.69 (1.34 to 2.13) | < 0.001 |

League-only robustness check (congestion counted from league matches only), 22,303 rows, 885 events:

| Exposure | Hazard ratio (95% CI) | p |
|---|---|---|
| Short rest (under 4 days) | 1.31 (1.07 to 1.60) | 0.008 |
| Matches in the prior 14 days (per match) | 1.16 (1.07 to 1.27) | < 0.001 |
| Short rest, muscle injuries only | 1.37 (1.02 to 1.84) | 0.037 |

Short rest is associated with a higher injury hazard in both analyses. The muscle-injury estimate is borderline in the league-only check. All estimates are associations, and the models explain only a modest share of injury risk (concordance 0.57 to 0.60).

## Repository structure

```
.
├── README.md
├── .gitignore
├── run_pipeline.sh              # runs the full pipeline (bash)
├── epl_injury_scraper.py        # optional: scrapes injury spells from Transfermarkt
├── clean_injuries.py            # raw injury CSV -> cleaned injury table
├── injury_mapping.py            # maps raw injury labels to categories
├── congestion_feature.py        # builds the player-match table with congestion and injury labels
├── fit_cox_model.py             # fits Cox models, writes hazard ratios and plots
├── data/
│   ├── raw/
│   │   └── epl_injuries_24_25_and_25_26.csv   # scraped injury spells (input)
│   ├── transfermarkt/           # match data, not committed (see Setup)
│   └── processed/               # generated, not committed
└── results/                     # main analysis outputs
    results_league/              # league-only robustness check outputs
```

## Data sources

- Injury spells: Transfermarkt, 2024/25 and 2025/26 seasons, all 20 Premier League squads. 1,581 records.
- Matches, appearances and players: transfermarkt-datasets (`games.csv.gz`, `appearances.csv.gz`, `players.csv.gz`), available from https://github.com/dcaribou/transfermarkt-datasets.

The match data is not stored in this repository. Download the three files and place them in `data/transfermarkt/`.

## Requirements

- Python 3.10 or later
- Packages:
  - pandas >= 2.0
  - numpy >= 1.24
  - lifelines >= 0.27
  - matplotlib >= 3.7
  - requests >= 2.31
  - beautifulsoup4 >= 4.12

Install with:

```
pip install pandas numpy lifelines matplotlib requests beautifulsoup4
```

## Setup

1. Clone the repository and open a terminal in the project root.
2. Install the packages listed above.
3. Create `data/transfermarkt/` and download `games.csv.gz`, `appearances.csv.gz` and `players.csv.gz` from the transfermarkt-datasets release into it.
4. Confirm `data/raw/epl_injuries_24_25_and_25_26.csv` is present.

## Running the pipeline

On Windows (PowerShell), run from the project root:

```
python clean_injuries.py --raw data\raw\epl_injuries_24_25_and_25_26.csv --out data\processed\epl_injuries_final.csv
python congestion_feature.py --data-dir data\transfermarkt --injuries data\processed\epl_injuries_final.csv --out data\processed\player_match_intervals.csv
python fit_cox_model.py --data data\processed\player_match_intervals.csv --outdir results --check-ph
```

On macOS or Linux, or with Git Bash on Windows:

```
./run_pipeline.sh
```

The league-only robustness check:

```
python congestion_feature.py --data-dir data/transfermarkt --injuries data/processed/epl_injuries_final.csv --out data/processed/player_match_intervals_league.csv --scope league
python fit_cox_model.py --data data/processed/player_match_intervals_league.csv --outdir results_league
```

## Outputs

- `data/processed/epl_injuries_final.csv`: cleaned injuries with injury categories.
- `data/processed/player_match_intervals.csv`: one row per player per match for EPL clubs, with rest, congestion, age, position, injury history and the 14-day outcome.
- `results/` and `results_league/`, each containing:
  - `hr_a.csv`, `hr_b.csv`, `hr_c.csv`: hazard ratios, 95% confidence intervals and p-values for models A, B and C
  - `forest_a.png`, `forest_b.png`, `forest_c.png`: forest plots of the same estimates
  - `cox_model_data.csv`: the survival dataset used for fitting

## Methods

- Unit of analysis: each player-match, for players who played in the Premier League in the study window (16 August 2024 to 24 May 2026).
- Rest: days since the player's previous match in any competition. Short rest means fewer than 4 days.
- Congestion: matches and minutes in the 14 and 30 days before each match, counted from all competitions (main analysis) or from league matches only (robustness check).
- Outcome: an injury onset within 14 days after the match. Injuries categorised as Illness or Fitness/Rest are excluded.
- Covariates: age at match, number of prior injuries (capped at 5), and whether the player returned from injury within the previous 30 days.
- Model: Cox proportional hazards regression with robust standard errors clustered by player. Position is used as a stratum, so each position has its own baseline hazard.
- Model C restricts events to muscle injuries (hamstring, groin/adductor, thigh, calf/shin, and unspecified muscle).

## Limitations

- Results are associations, not causal effects. Injuries can also change players' rest and match load.
- The muscle-injury estimate is borderline in the league-only analysis.
- Concordance is modest (0.57 to 0.60), so most variation in injury risk is not explained by these variables.
- Injury data runs to 24 May 2026, and the match data is limited to the same window.
- Injury labels are grouped by keyword rules in `injury_mapping.py`. Labels that do not match a rule are reported as "Other" and are not assigned to a category.

## Notes on the data

Transfermarkt data is used for research purposes. Please check the terms of use of the source before reusing the scraped data.
