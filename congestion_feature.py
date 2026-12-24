"""
Builds the player-match table for the fixture-congestion / injury project.

What it does
  * Computes rest / congestion features from ALL competitions a player appeared
    in (league, cups, Europe, internationals) when --scope all (default), so
    midweek cup and European games count toward congestion.
  * Looks back BUFFER_DAYS before the first league match so early-season rows
    don't get missing rest_days.
  * Keeps only matches played for a Premier League club in that season, because
    injury data was only scraped for EPL squads.
  * Merges the cleaned injuries file, builds the 14-day label, and adds injury
    history features (prior injuries, recently returned from injury) so the
    model can separate "long rest" from "was injured".

Inputs
  --data-dir   folder with the unzipped transfermarkt-datasets .csv.gz files
  --injuries   cleaned injuries CSV: season, club, player,
               transfermarkt_player_id, injury, injury_category,
               injury_date, recovery_date, days_out, ...

Usage
  python congestion_feature.py --data-dir transfermarkt-datasets \
      --injuries epl_injuries_final.csv --out player_match_intervals.csv
"""

import argparse
import os
import numpy as np
import pandas as pd

SHORT_REST_DAYS = 4            # exposure: rest_days < 4
REST_CAP_DAYS = 14             # cap so summer / injury gaps don't dominate
HORIZON_DAYS = 14              # label window after a match
RETURN_WINDOW_DAYS = 30        # "recently returned from injury"
BUFFER_DAYS = 60               # look-back before first league match
DEFAULT_EXCLUDE = "Illness,Fitness/Rest"   # not physical injuries


# --------------------------------------------------------------------------
# Loading
# --------------------------------------------------------------------------
def load_tables(data_dir, competition_id="GB1", seasons=None, scope="all"):
    games = pd.read_csv(
        os.path.join(data_dir, "games.csv.gz"),
        usecols=["game_id", "competition_id", "season", "date",
                 "home_club_id", "away_club_id"]
    )
    games["date"] = pd.to_datetime(games["date"], errors="coerce")

    league = games[games["competition_id"] == competition_id]
    if seasons is not None:
        league = league[league["season"].isin(seasons)]
    win_start, win_end = league["date"].min(), league["date"].max()

    # (season, club_id) pairs that were in the league that season
    epl_pairs = pd.concat([
        league[["season", "home_club_id"]].rename(columns={"home_club_id": "club_id"}),
        league[["season", "away_club_id"]].rename(columns={"away_club_id": "club_id"}),
    ]).drop_duplicates()
    epl_pairs["season"] = epl_pairs["season"].astype("Int64")
    epl_pairs["club_id"] = epl_pairs["club_id"].astype("Int64")
    epl_pairs["is_epl_club"] = True

    appearances = pd.read_csv(
        os.path.join(data_dir, "appearances.csv.gz"),
        usecols=["appearance_id", "game_id", "player_id", "player_club_id",
                 "date", "player_name", "competition_id", "minutes_played"]
    )
    appearances = appearances.merge(
        games[["game_id", "season", "date"]].rename(columns={"date": "game_date"}),
        on="game_id", how="left"
    )
    appearances["date"] = pd.to_datetime(appearances["date"], errors="coerce")
    appearances["date"] = appearances["date"].fillna(appearances["game_date"])
    appearances = appearances.dropna(subset=["date"])

    lo = win_start - pd.Timedelta(days=BUFFER_DAYS)
    appearances = appearances[(appearances["date"] >= lo) & (appearances["date"] <= win_end)]

    if scope == "league":
        appearances = appearances[appearances["competition_id"] == competition_id]

    # Players who played a league match in the window (includes never-injured
    # players, who are absent from the injuries file but must stay as negatives)
    epl_players = appearances.loc[
        (appearances["competition_id"] == competition_id) &
        (appearances["date"] >= win_start), "player_id"
    ].unique()
    appearances = appearances[appearances["player_id"].isin(epl_players)].copy()

    appearances["season"] = appearances["season"].astype("Int64")
    appearances["player_club_id"] = appearances["player_club_id"].astype("Int64")

    players = pd.read_csv(
        os.path.join(data_dir, "players.csv.gz"),
        usecols=["player_id", "name", "date_of_birth", "position",
                 "sub_position", "country_of_citizenship"]
    )
    return appearances, players, epl_pairs, win_start, win_end


# --------------------------------------------------------------------------
# Congestion features
# --------------------------------------------------------------------------
def add_rolling_features(df, windows=(14, 30)):
    """Matches and minutes in the `w` days BEFORE each match (match excluded).
    df must be sorted by player_id, date with a clean RangeIndex."""
    cnt = {w: np.zeros(len(df), dtype=int) for w in windows}
    mins = {w: np.zeros(len(df), dtype=float) for w in windows}
    dates_all = df["date"].values
    minutes_all = df["minutes_played"].fillna(0).values.astype(float)

    for _, idx in df.groupby("player_id").indices.items():
        d = dates_all[idx]
        cs = np.concatenate([[0.0], np.cumsum(minutes_all[idx])])
        hi = np.searchsorted(d, d, side="left")
        for w in windows:
            lo = np.searchsorted(d, d - np.timedelta64(w, "D"), side="left")
            cnt[w][idx] = hi - lo
            mins[w][idx] = cs[hi] - cs[lo]

    for w in windows:
        df[f"matches_last_{w}d"] = cnt[w]
        df[f"minutes_last_{w}d"] = mins[w]
    return df


def compute_congestion(appearances, competition_id="GB1"):
    df = appearances.sort_values(["player_id", "date"]).reset_index(drop=True)
    df["prev_match_date"] = df.groupby("player_id")["date"].shift(1)
    df["rest_days"] = (df["date"] - df["prev_match_date"]).dt.days
    df["rest_days_capped"] = df["rest_days"].clip(upper=REST_CAP_DAYS)
    df["short_rest"] = np.where(df["rest_days"].isna(), np.nan,
                                (df["rest_days"] < SHORT_REST_DAYS).astype(float))
    df["is_league_match"] = (df["competition_id"] == competition_id).astype(int)
    print("  computing rolling match/minute counts (14d, 30d)...")
    return add_rolling_features(df)


# --------------------------------------------------------------------------
# Injuries: labels + history
# --------------------------------------------------------------------------
def merge_injuries(feature_df, injuries_path, exclude=DEFAULT_EXCLUDE):
    """
    Label columns
      days_to_injury        days from the match to the player's NEXT injury onset
      next_injury_category  category of that injury
      injured_within_14d    1 if an onset falls 0-14 days after the match
    History columns (use only information available at the match date)
      prior_injuries_count      injury onsets before the match (since mid-2024)
      days_since_last_injury_end days since the player last recovered
      recent_return             1 if recovered within the last 30 days
    """
    inj = pd.read_csv(injuries_path)
    inj["injury_date"] = pd.to_datetime(inj["injury_date"], errors="coerce")
    inj["recovery_date"] = pd.to_datetime(inj["recovery_date"], errors="coerce")
    excl = [e.strip() for e in exclude.split(",") if e.strip()]
    n0 = len(inj)
    inj = inj[~inj["injury_category"].isin(excl)]
    print(f"  injuries: {n0} rows -> {len(inj)} after excluding {excl}")

    inj = inj.rename(columns={"transfermarkt_player_id": "player_id",
                              "injury_date": "Injury_Date",
                              "recovery_date": "Recovery_Date",
                              "injury_category": "next_injury_category"})
    inj["player_id"] = inj["player_id"].astype(str)
    feature_df = feature_df.copy()
    feature_df["player_id"] = feature_df["player_id"].astype(str)

    # merge_asof needs both sides sorted by the 'on' key (date), not by player
    feature_df = feature_df.sort_values("date").reset_index(drop=True)

    # --- next injury (forward) -> labels
    nxt = inj.sort_values("Injury_Date")[["player_id", "Injury_Date", "next_injury_category"]]
    merged = pd.merge_asof(feature_df, nxt, left_on="date", right_on="Injury_Date",
                           by="player_id", direction="forward")
    merged["days_to_injury"] = (merged["Injury_Date"] - merged["date"]).dt.days
    merged["injured_within_14d"] = (
        (merged["days_to_injury"] >= 0) & (merged["days_to_injury"] <= HORIZON_DAYS)
    ).astype(int)

    # --- last recovery (backward) -> return-from-injury feature
    ended = (inj.dropna(subset=["Recovery_Date"])
                .sort_values("Recovery_Date")[["player_id", "Recovery_Date"]])
    merged = merged.sort_values("date").reset_index(drop=True)
    merged = pd.merge_asof(merged, ended, left_on="date", right_on="Recovery_Date",
                           by="player_id", direction="backward")
    merged["days_since_last_injury_end"] = (merged["date"] - merged["Recovery_Date"]).dt.days
    merged["recent_return"] = (
        merged["days_since_last_injury_end"] <= RETURN_WINDOW_DAYS).astype(int)

    # --- prior injury count (onsets strictly before the match)
    merged = merged.sort_values(["player_id", "date"]).reset_index(drop=True)
    onsets = {pid: np.sort(g["Injury_Date"].values) for pid, g in inj.groupby("player_id")}
    prior = np.zeros(len(merged), dtype=int)
    dates_all = merged["date"].values
    for pid, idx in merged.groupby("player_id").indices.items():
        if pid in onsets:
            prior[idx] = np.searchsorted(onsets[pid], dates_all[idx], side="left")
    merged["prior_injuries_count"] = prior
    return merged


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--injuries", required=True)
    ap.add_argument("--competition", default="GB1")
    ap.add_argument("--seasons", default="2024,2025",
                    help="Season start years, e.g. '2024,2025'; 'all' keeps everything.")
    ap.add_argument("--scope", choices=["all", "league"], default="all",
                    help="'all' = congestion from every competition (recommended); "
                         "'league' = league matches only.")
    ap.add_argument("--exclude-categories", default=DEFAULT_EXCLUDE,
                    help="Comma-separated injury_category values to drop ('' keeps all).")
    ap.add_argument("--out", default="player_match_intervals.csv")
    args = ap.parse_args()

    seasons = None if args.seasons.lower() == "all" else [int(s) for s in args.seasons.split(",")]

    print("Loading tables...")
    apps, players, epl_pairs, win_start, win_end = load_tables(
        args.data_dir, args.competition, seasons, args.scope)
    print(f"  window {win_start.date()} -> {win_end.date()}, "
          f"{len(apps)} appearances (incl. look-back) for {apps['player_id'].nunique()} players")

    print("Computing rest days and congestion windows...")
    feat = compute_congestion(apps, args.competition)

    # keep only matches played for an EPL club in that season, inside the window
    feat = feat.merge(epl_pairs, left_on=["season", "player_club_id"],
                      right_on=["season", "club_id"], how="left")
    feat = feat[(feat["is_epl_club"] == True) &
                (feat["date"] >= win_start) & (feat["date"] <= win_end)].copy()
    print(f"  kept {len(feat)} matches played for EPL clubs inside the window")

    print("Merging player metadata (age, position)...")
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    feat = feat.merge(players, on="player_id", how="left")
    feat["age_at_match"] = (feat["date"] - feat["date_of_birth"]).dt.days / 365.25

    print("Merging injury data...")
    feat = merge_injuries(feat, args.injuries, args.exclude_categories)

    cols = [
        "player_id", "player_name", "season", "date", "competition_id", "is_league_match",
        "player_club_id", "minutes_played",
        "rest_days", "rest_days_capped", "short_rest",
        "matches_last_14d", "matches_last_30d", "minutes_last_14d", "minutes_last_30d",
        "age_at_match", "position", "sub_position",
        "prior_injuries_count", "days_since_last_injury_end", "recent_return",
        "days_to_injury", "next_injury_category", "injured_within_14d",
    ]
    feat = feat[[c for c in cols if c in feat.columns]]
    feat.to_csv(args.out, index=False)

    print(f"\nSaved {len(feat)} rows to {args.out}")
    print(feat.head(8).to_string())
    print("\nMatches by competition (shows whether cups/Europe are included):")
    print(feat["competition_id"].value_counts().head(12))
    print("\nInjury label distribution (injured_within_14d):")
    print(feat["injured_within_14d"].value_counts())
    print(f"Positive rate: {feat['injured_within_14d'].mean():.3%}")
    print(f"short_rest share: {feat['short_rest'].mean():.3%}")
    print(f"Rows with rest_days missing: {feat['rest_days'].isna().sum()}")


if __name__ == "__main__":
    main()
