"""How well calibrated are the Cox model's 14-day injury risks? (cross-validated by player)
Run: python calibration.py player_match_intervals.csv"""
import os, sys
import numpy as np, pandas as pd
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from common import load

df = load(sys.argv[1] if len(sys.argv) > 1 else "player_match_intervals.csv")
os.makedirs("results", exist_ok=True)
H = 15                                                     # injury onset within 0-14 days
y = df["injured_within_14d"].astype(int).values
d = pd.DataFrame({"short_rest": (df["rest_days"] < 4).astype(float),
                  "matches_14d": df["matches_last_14d"].astype(float),
                  "age": df["age_at_match"],
                  "prior": df["prior_injuries_count"].clip(upper=5),
                  "recent_return": df["recent_return"].astype(float),
                  "position": df["position"].fillna("Unknown"),
                  "t": np.where(y == 1, df["days_to_injury"] + 1, H), "e": y})

risk = np.zeros(len(d))
for tr, te in GroupKFold(5).split(d, groups=df["player_id"]):
    m = CoxPHFitter(penalizer=0.001).fit(d.iloc[tr], "t", "e", strata=["position"])
    risk[te] = 1 - m.predict_survival_function(d.iloc[te], times=[H]).iloc[0].reindex(d.index[te]).values

lp = np.log(risk / (1 - risk)).reshape(-1, 1)
lr = LogisticRegression(C=1e6).fit(lp, y)
brier = np.mean((risk - y) ** 2)
print(f"AUC               {roc_auc_score(y, risk):.3f}   (0.55-0.65 is normal for injury models)")
print(f"Brier score       {brier:.4f}   (skill vs average risk: {1 - brier / (y.mean() * (1 - y.mean())):+.3f})")
print(f"Calibration slope {lr.coef_[0][0]:.2f}   (1 = perfect; <1 = predictions too extreme)")
print(f"Mean predicted    {risk.mean():.3f}  vs observed {y.mean():.3f}")

tab = (pd.DataFrame({"predicted": risk, "observed": y, "bin": pd.qcut(risk, 10, duplicates="drop")})
       .groupby("bin", observed=True)[["predicted", "observed"]].mean())
tab.to_csv("results/calibration_table.csv", index=False)
print("\nBy risk decile:\n", tab.round(3).to_string(index=False))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
lim = tab.max().max() * 1.1
plt.plot([0, lim], [0, lim], "--", color="grey")
plt.plot(tab["predicted"], tab["observed"], "o-")
plt.xlabel("predicted 14-day injury risk"); plt.ylabel("observed rate"); plt.title("Calibration")
plt.savefig("results/calibration_plot.png", dpi=150, bbox_inches="tight")
