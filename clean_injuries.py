import argparse
import os
import pandas as pd
from injury_mapping import categorize

RENAME = {
    "Season": "season",
    "Club": "club",
    "Player": "player",
    "Transfermarkt_Player_ID": "transfermarkt_player_id",
    "Injury": "injury",
    "Injury_Date": "injury_date",
    "Recovery_Date": "recovery_date",
    "Days_Out": "days_out",
    "TM_Total_Games_Missed": "games_missed",
}


def clean(raw_path, out_path):
    df = pd.read_csv(raw_path, dtype=str)
    df.columns = [c.strip() for c in df.columns]
    missing = set(RENAME) - set(df.columns)
    if missing:
        raise SystemExit(f"Missing columns in {raw_path}: {sorted(missing)}")

    df = df.rename(columns=RENAME)
    n_raw = len(df)
    df = df.drop_duplicates()
    print(f"rows: {n_raw} raw, {n_raw - len(df)} exact duplicates dropped")

    for col in ["season", "club", "player", "injury"]:
        df[col] = df[col].str.strip()

    df["injury_category"] = df["injury"].map(categorize)

    df["injury_date"] = pd.to_datetime(df["injury_date"], format="%d/%m/%Y", errors="coerce")
    df["recovery_date"] = pd.to_datetime(df["recovery_date"], format="%d/%m/%Y", errors="coerce")

    bad_dates = df["injury_date"].isna().sum()
    if bad_dates:
        raise SystemExit(f"{bad_dates} rows have an unparseable injury_date (expected dd/mm/yyyy)")

    df["days_out"] = pd.to_numeric(df["days_out"].str.extract(r"(\d+)")[0], errors="coerce")
    df["games_missed"] = pd.to_numeric(df["games_missed"], errors="coerce")
    df["transfermarkt_player_id"] = pd.to_numeric(
        df["transfermarkt_player_id"], errors="coerce").astype("Int64")

    recovery_missing = df["recovery_date"].isna().sum()
    recovery_before_onset = (df["recovery_date"] < df["injury_date"]).sum()
    print(f"recovery_date missing: {recovery_missing}")
    print(f"recovery_date before injury_date: {recovery_before_onset}")

    df = df[["season", "club", "player", "transfermarkt_player_id", "injury",
             "injury_category", "injury_date", "recovery_date", "days_out",
             "games_missed"]]
    df = df.sort_values(["player", "injury_date"]).reset_index(drop=True)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    df.to_csv(out_path, index=False, date_format="%Y-%m-%d")

    print(f"wrote {len(df)} rows to {out_path}")
    print("\ninjury_category counts:")
    print(df["injury_category"].value_counts().to_string())
    unmapped = df.loc[df["injury_category"] == "Other", "injury"].value_counts()
    if len(unmapped):
        print("\nlabels mapped to Other (review these):")
        print(unmapped.to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    clean(args.raw, args.out)


if __name__ == "__main__":
    main()