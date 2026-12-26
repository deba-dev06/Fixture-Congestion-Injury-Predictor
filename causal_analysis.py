"""Short rest vs normal rest: crude vs propensity-weighted (IPW-ATT) hazard ratios.
Run: python causal_analysis.py player_match_intervals.csv"""
import os, sys
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from common import load, add_followup

df = add_followup(load(sys.argv[1] if len(sys.argv) > 1 else "player_match_intervals.csv"))
os.makedirs("results", exist_ok=True)

# Covariates known BEFORE the match (not matches_last_14d: short rest causes it)
X = pd.DataFrame({"age": df["age_at_match"],
                  "prior": df["prior_injuries_count"].clip(upper=5),
                  "recent_return": df["recent_return"].astype(float)})
if "is_league_match" in df:
    X["league_match"] = df["is_league_match"].astype(float)
for col in ["position", "player_club_id", "season"]:
    if col in df:
        X = X.join(pd.get_dummies(df[col].fillna("NA").astype(str), prefix=col, drop_first=True, dtype=float))
X = X.join(pd.get_dummies(df["date"].dt.month.astype(str), prefix="month", drop_first=True, dtype=float))
X = X.loc[:, X.std() > 0]
Z = (X - X.mean()) / X.std()


def hr(event, treat, w=None):
    d = pd.DataFrame({"pid": df["player_id"], "t": df["duration"], "e": df[event], "x": treat})
    if w is not None:
        d["w"] = w
    c = CoxPHFitter().fit(d, "t", "e", cluster_col="pid", robust=True,
                          weights_col="w" if w is not None else None).summary.loc["x"]
    return c["exp(coef)"], c["exp(coef) lower 95%"], c["exp(coef) upper 95%"], c["p"]


def smd(treat, w=None):
    w = np.ones(len(treat)) if w is None else w
    t = treat == 1
    out = {}
    for c in X:
        m1, m0 = np.average(X[c][t], weights=w[t]), np.average(X[c][~t], weights=w[~t])
        s = np.sqrt((X[c][t].var() + X[c][~t].var()) / 2)
        out[c] = abs(m1 - m0) / s
    return pd.Series(out)


rows = []
for cutoff in [4, 5, 6]:
    treat = (df["rest_days"] < cutoff).astype(int).values
    if treat.sum() < 200:
        continue
    ps = np.clip(LogisticRegression(max_iter=3000).fit(Z, treat).predict_proba(Z)[:, 1], 1e-4, 1 - 1e-4)
    w = np.where(treat == 1, 1.0, ps / (1 - ps))
    w = np.minimum(w, np.quantile(w[treat == 0], 0.99))          # trim extreme weights
    if cutoff == 4:
        print(f"Balance (max standardized difference, want < 0.10): "
              f"before {smd(treat).max():.3f} -> after weighting {smd(treat, w).max():.3f}")
    for outcome in (["all", "muscle"] if cutoff == 4 else ["all"]):
        for name, ww in [("crude", None), ("adjusted (IPW)", w)]:
            h, lo, hi, p = hr(f"event_{outcome}", treat, ww)
            e = (lo if lo > 1 else 1) if h > 1 else 1             # E-value of CI bound
            e = e + np.sqrt(e * (e - 1))
            rows.append(dict(rest_under_days=cutoff, outcome=outcome, method=name,
                             HR=h, CI_low=lo, CI_high=hi, p=p, E_value_CI=e))

res = pd.DataFrame(rows)
res.to_csv("results/causal_results.csv", index=False)
print(res.round(3).to_string(index=False))
print("\nUse the 'adjusted (IPW)' rows. E_value_CI = confounder strength needed to explain away the CI bound (1 = none).")
