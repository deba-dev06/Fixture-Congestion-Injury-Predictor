import numpy as np, pandas as pd

MUSCLE = ["Hamstring", "Muscle (unspecified)", "Thigh", "Groin/Adductor", "Calf/Shin"]


def load(path):
    df = pd.read_csv(path, parse_dates=["date"]).dropna(subset=["rest_days", "age_at_match"])
    return df.sort_values(["player_id", "date"]).reset_index(drop=True)


def add_followup(df):
    """Follow-up ends at next injury (event), next appearance, or 14 days (censored)."""
    gap = (df.groupby("player_id")["date"].shift(-1) - df["date"]).dt.days
    fu = gap.clip(upper=14).fillna(14).clip(lower=1)
    onset = df["days_to_injury"]
    hit = onset.notna() & (onset < fu)
    df["duration"] = np.where(hit, onset.fillna(0) + 1, fu).astype(float)
    df["event_all"] = hit.astype(int)
    df["event_muscle"] = (hit & df["next_injury_category"].isin(MUSCLE)).astype(int)
    return df
