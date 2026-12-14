import argparse
import os
import pandas as pd
import numpy as np


def load_base_tables(data_dir, competition_id="GB1", seasons=None):
    games = pd.read_csv(
        os.path.join(data_dir, "games.csv.gz"),
        usecols=["game_id", "competition_id", "season", "date",
                 "home_club_id", "away_club_id", "home_club_name",
                 "away_club_name", "stadium"]
    )
    games = games[games["competition_id"] == competition_id].copy()
    if seasons is not None:
        games = games[games["season"].isin(seasons)].copy()

    # keep only the game_ids that survived the season filter, so appearances
    # outside the chosen seasons are dropped too
    kept_game_ids = set(games["game_id"])

    appearances = pd.read_csv(
        os.path.join(data_dir, "appearances.csv.gz"),
        usecols=["appearance_id", "game_id", "player_id", "player_club_id",
                 "date", "player_name", "competition_id", "minutes_played",
                 "yellow_cards", "red_cards", "goals", "assists"]
    )
    appearances = appearances[appearances["competition_id"] == competition_id].copy()
    if seasons is not None:
        appearances = appearances[appearances["game_id"].isin(kept_game_ids)].copy()

    players = pd.read_csv(
        os.path.join(data_dir, "players.csv.gz"),
        usecols=["player_id", "name", "date_of_birth", "position",
                 "sub_position", "country_of_citizenship"]
    )

    return games, appearances, players


def compute_rest_and_congestion(appearances, games):
    """
    For every player appearance, compute:
      - rest_days: days since this player's previous match in this
        competition
      - matches_last_14d / matches_last_30d: rolling match counts
    """
    df = appearances.merge(
        games[["game_id", "date"]].rename(columns={"date": "game_date"}),
        on="game_id", how="left"
    )
    # prefer the game's own date; appearances.date should match but just in case
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df["game_date"] = pd.to_datetime(df["game_date"], errors="coerce")
    df["date"] = df["date"].fillna(df["game_date"])
    df = df.dropna(subset=["date"])
    df = df.sort_values(["player_id", "date"]).reset_index(drop=True)

    df["prev_match_date"] = df.groupby("player_id")["date"].shift(1)
    df["rest_days"] = (df["date"] - df["prev_match_date"]).dt.days

    def rolling_count(group, window_days):
        dates = group["date"].values
        counts = np.zeros(len(dates), dtype=int)
        for i, d in enumerate(dates):
            lo = d - np.timedelta64(window_days, "D")
            counts[i] = np.sum((dates >= lo) & (dates < d))
        return counts

    print("  computing 14-day rolling match counts...")
    df["matches_last_14d"] = (
        df.groupby("player_id", group_keys=False)
          .apply(lambda g: pd.Series(rolling_count(g, 14), index=g.index))
    )
    print("  computing 30-day rolling match counts...")
    df["matches_last_30d"] = (
        df.groupby("player_id", group_keys=False)
          .apply(lambda g: pd.Series(rolling_count(g, 30), index=g.index))
    )

    return df


def merge_injuries(feature_df, injuries_path):
    """
    Joins scraped injury data onto the feature table using
    Transfermarkt_Player_ID as the key, and creates:
      - days_to_injury: days from this match to the player's next
        recorded injury onset (negative/NaN if none follows)
      - injured_within_14d: binary label, 1 if an injury starts within
        14 days after this match
    """
    inj = pd.read_csv(injuries_path)
    inj["Injury_Date"] = pd.to_datetime(inj["Injury_Date"], format="%b %d, %Y", errors="coerce")
    inj = inj.dropna(subset=["Injury_Date"])
    inj = inj.rename(columns={"Transfermarkt_Player_ID": "player_id"})
    inj["player_id"] = inj["player_id"].astype(str)
    feature_df["player_id"] = feature_df["player_id"].astype(str)

    inj_sorted = inj.sort_values(["player_id", "Injury_Date"])
    feature_df = feature_df.sort_values(["player_id", "date"])

    merged = pd.merge_asof(
        feature_df, inj_sorted[["player_id", "Injury_Date"]],
        left_on="date", right_on="Injury_Date",
        by="player_id", direction="forward"
    )
    merged["days_to_injury"] = (merged["Injury_Date"] - merged["date"]).dt.days

    HORIZON_DAYS = 14
    merged["injured_within_14d"] = (
        (merged["days_to_injury"] >= 0) & (merged["days_to_injury"] <= HORIZON_DAYS)
    ).astype(int)

    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True, help="Folder with the unzipped .csv.gz files")
    ap.add_argument("--injuries", required=True, help="Path to scraped injuries CSV")
    ap.add_argument("--competition", default="GB1", help="competition_id (GB1 = Premier League)")
    ap.add_argument("--seasons", default="2024,2025",
                     help="Comma-separated season-start years to keep, e.g. '2024,2025' "
                          "for the 24/25 and 25/26 seasons. Pass 'all' to keep every season.")
    ap.add_argument("--out", default="player_match_intervals.csv")
    args = ap.parse_args()

    seasons = None if args.seasons.lower() == "all" else [int(s) for s in args.seasons.split(",")]

    print("Loading base tables...")
    games, appearances, players = load_base_tables(args.data_dir, args.competition, seasons)
    print(f"  games: {len(games)} rows, appearances: {len(appearances)} rows, players: {len(players)} rows")

    print("Computing rest days and congestion windows...")
    feat = compute_rest_and_congestion(appearances, games)

    print("Merging player metadata (age, position)...")
    players["date_of_birth"] = pd.to_datetime(players["date_of_birth"], errors="coerce")
    feat = feat.merge(players, on="player_id", how="left")
    feat["age_at_match"] = (feat["date"] - feat["date_of_birth"]).dt.days / 365.25

    print("Merging scraped injury data...")
    feat = merge_injuries(feat, args.injuries)

    cols = [
        "player_id", "player_name", "date", "player_club_id",
        "minutes_played", "rest_days", "matches_last_14d", "matches_last_30d",
        "age_at_match", "position", "sub_position",
        "days_to_injury", "injured_within_14d",
    ]
    feat = feat[[c for c in cols if c in feat.columns]]
    feat.to_csv(args.out, index=False)
    print(f"\nSaved {len(feat)} rows to {args.out}")
    print(feat.head(10))
    print("\nInjury label distribution:")
    print(feat["injured_within_14d"].value_counts())


if __name__ == "__main__":
    main()