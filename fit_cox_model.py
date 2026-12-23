
import argparse
import os
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter


MUSCLE = [
    "Hamstring",
    "Muscle (unspecified)",
    "Thigh",
    "Groin/Adductor",
    "Calf/Shin"
]

FOLLOWUP_CAP = 14
PRIOR_CAP = 5


# --------------------------------------------------
# 1. PREPARE SURVIVAL DATA
# --------------------------------------------------

def build_survival(df, muscle_only=False):

    df = df.sort_values(["player_id", "date"]).copy()

    next_date = df.groupby("player_id")["date"].shift(-1)

    gap = (next_date - df["date"]).dt.days

    followup = (
        gap.clip(upper=FOLLOWUP_CAP)
        .fillna(FOLLOWUP_CAP)
        .clip(lower=1)
    )

    onset = df["days_to_injury"]

    in_window = onset.notna() & (onset < followup)

    if muscle_only:
        event = (
            in_window
            & df["next_injury_category"].isin(MUSCLE)
        )
    else:
        event = in_window

    df["event"] = event.astype(int)

    df["duration"] = np.where(
        in_window,
        onset.fillna(0) + 1,
        followup
    ).astype(float)

    return df


# --------------------------------------------------
# 2. CREATE BASE COVARIATES
# --------------------------------------------------

def base_covariates(df):

    X = pd.DataFrame(index=df.index)

    X["age"] = df["age_at_match"]

    X["prior_injuries"] = (
        df["prior_injuries_count"].clip(upper=PRIOR_CAP)
    )

    X["recent_return"] = df["recent_return"].astype(float)

    # Convert playing positions into dummy variables
    pos = df["position"].fillna("Unknown")

    d = pd.get_dummies(
        pos,
        prefix="pos",
        dtype=float
    )

    # Midfield is the reference position
    if "pos_Midfield" in d.columns:
        d = d.drop(columns="pos_Midfield")
    elif len(d.columns) > 0:
        d = d.drop(columns=d.columns[0])

    return pd.concat([X, d], axis=1)


# --------------------------------------------------
# 3. CREATE MODEL DATA WITH INTERACTIONS
# --------------------------------------------------

def make_model_data(df, exposure):
    X = base_covariates(df)
    X = X.drop(columns=[c for c in X.columns if c.startswith("pos_")])
    X.insert(0, exposure, df[exposure].astype(float))

    out = pd.concat([df[["player_id", "duration", "event"]], X], axis=1)
    out["position"] = df["position"].fillna("Unknown")
    out = out.dropna()

    const = [c for c in X.columns if out[c].std() == 0]
    if const:
        print(f"  Dropping constant variables: {const}")
        out = out.drop(columns=const)
    return out
def crude_rates(df, col):

    g = df.groupby(col).agg(
        rows=("event", "size"),
        events=("event", "sum"),
        days=("duration", "sum")
    )

    g["injuries_per_1000_player_days"] = (
        1000 * g["events"] / g["days"]
    )

    return g


# --------------------------------------------------
# 5. FIT COX REGRESSION AND REPORT RESULTS
# --------------------------------------------------

def fit_and_report(name, data, outdir, penalizer):

    print(f"\n{'=' * 70}")
    print(name)
    print(f"{'=' * 70}")

    print(
        f"Rows={len(data)} "
        f"Players={data['player_id'].nunique()} "
        f"Events={int(data['event'].sum())}"
    )

    cph = CoxPHFitter(penalizer=penalizer)

    cph.fit(data, duration_col="duration", event_col="event",
        cluster_col="player_id", robust=True, strata=["position"])
    s = cph.summary[
        [
            "exp(coef)",
            "exp(coef) lower 95%",
            "exp(coef) upper 95%",
            "p"
        ]
    ].copy()

    s.columns = [
        "HR",
        "CI_low",
        "CI_high",
        "p"
    ]

    print("\nHazard Ratios:")
    print(s.round(3).to_string())

    print(
        f"\nConcordance (C-index): "
        f"{cph.concordance_index_:.3f}"
    )

    # Save results
    filename = (
        name.split(":")[0]
        .strip()
        .lower()
        .replace(" ", "_")
    )

    s.to_csv(
        os.path.join(outdir, f"hr_{filename}.csv")
    )

    # Generate forest plot
    try:

        import matplotlib
        matplotlib.use("Agg")

        import matplotlib.pyplot as plt

        ax = cph.plot(hazard_ratios=True)

        ax.set_title(name)

        plt.tight_layout()

        plt.savefig(
            os.path.join(
                outdir,
                f"forest_{filename}.png"
            ),
            dpi=150
        )

        plt.close()

    except Exception as e:

        print(f"Plot skipped: {e}")

    return cph


# --------------------------------------------------
# 6. MAIN PROGRAM
# --------------------------------------------------

def main():

    ap = argparse.ArgumentParser()

    ap.add_argument(
        "--data",
        default="player_match_intervals.csv"
    )

    ap.add_argument(
        "--outdir",
        default="results"
    )

    ap.add_argument(
        "--penalizer",
        type=float,
        default=0.0
    )

    ap.add_argument(
        "--check-ph",
        action="store_true"
    )

    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)

    # Load dataset
    df = pd.read_csv(
        args.data,
        parse_dates=["date"]
    )

    n0 = len(df)

    df = df.dropna(
        subset=["rest_days", "age_at_match"]
    )

    print(
        f"Loaded {n0} rows; "
        f"{len(df)} after removing missing rest_days/age"
    )

    # Prepare survival data
    surv = build_survival(df)

    surv.to_csv(
        os.path.join(args.outdir, "cox_model_data.csv"),
        index=False
    )

    # Crude injury rates
    print("\nCrude injury rate by short_rest:")

    print(
        crude_rates(surv, "short_rest")
        .round(2)
        .to_string()
    )

    # ------------------------------------------------
    # MODEL A: SHORT REST + POSITION INTERACTION
    # ------------------------------------------------

    dataA = make_model_data(
        surv,
        "short_rest"
    )

    cphA = fit_and_report(
        "A: Short rest, all physical injuries",
        dataA,
        args.outdir,
        args.penalizer
    )

    # ------------------------------------------------
    # MODEL B: MATCH FREQUENCY + POSITION INTERACTION
    # ------------------------------------------------

    dataB = make_model_data(
        surv,
        "matches_last_14d"
    )

    fit_and_report(
        "B: Matches in prior 14 days, all physical injuries",
        dataB,
        args.outdir,
        args.penalizer
    )

    # ------------------------------------------------
    # MODEL C: MUSCLE INJURIES + POSITION INTERACTION
    # ------------------------------------------------

    survC = build_survival(
        df,
        muscle_only=True
    )

    dataC = make_model_data(
        survC,
        "short_rest"
    )

    fit_and_report(
        "C: Short rest, muscle injuries only",
        dataC,
        args.outdir,
        args.penalizer
    )

    # ------------------------------------------------
    # PROPORTIONAL HAZARDS CHECK
    # ------------------------------------------------

    if args.check_ph:

        print("\nProportional Hazards Check:")

        try:

            cphA.check_assumptions(
                dataA,
                p_value_threshold=0.01,
                show_plots=False
            )

        except Exception as e:

            print(f"PH check skipped: {e}")

    print(
        f"\nResults saved in ./{args.outdir}/"
    )


if __name__ == "__main__":
    main()