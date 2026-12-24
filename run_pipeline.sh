#!/usr/bin/env bash
set -euo pipefail

RAW=data/raw/epl_injuries_24_25_and_25_26.csv
INJ=data/processed/epl_injuries_final.csv
MATCHES=data/processed/player_match_intervals.csv
TM=data/transfermarkt

python clean_injuries.py --raw "$RAW" --out "$INJ"
python congestion_feature.py --data-dir "$TM" --injuries "$INJ" --out "$MATCHES"
python fit_cox_model.py --data "$MATCHES" --outdir results --check-ph