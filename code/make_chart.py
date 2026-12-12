# Draws uplift_chart.png from the tables uplift.py saves.
# Usage: python3 make_chart.py <out_dir>
import sys, json
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = sys.argv[1]
plt.style.use("default")
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
                     "axes.facecolor": "white", "axes.edgecolor": "#bdbdbd", "axes.axisbelow": True})
s = json.load(open(f"{out}/summary.json"))
dec = pd.read_csv(f"{out}/deciles.csv")
cur = pd.read_csv(f"{out}/capture_curves.csv").rename(columns={"Unnamed: 0": "model"})
bestm = s["best_model"]
s30 = s["models"][bestm]["extra_share_top30"]

colors = {"T-learner": "#257de0", "X-learner": "#f47230", "Uplift forest": "#00b894"}
fig, ax = plt.subplots(1, 2, figsize=(11, 4.8), dpi=200)
fig.subplots_adjust(top=0.80, bottom=0.17, left=0.07, right=0.98, wspace=0.25)
for m, cv in cur.groupby("model", sort=False):
    ax[0].plot([0] + list(cv.share_targeted * 100), [0] + list(cv.share_of_all_extra * 100), color=colors[m], lw=2, label=m)
ax[0].plot([0, 100], [0, 100], color="#9a9a9a", lw=1.5, ls="--", label="Random targeting")
ax[0].set_xlabel("Share of people shown the offer (%)")
ax[0].set_ylabel("Share of all extra visits won (%)")
ax[0].legend(frameon=False, fontsize=8, loc="lower right")
ax[0].grid(color="#ececec", lw=0.6)
ax[0].set_xlim(0, 100); ax[0].set_ylim(0, 102)
ax[1].bar(dec.decile, dec.uplift_points, color="#257de0", width=0.75)
ax[1].axhline(0, color="#6b6b6b", lw=0.8)
ax[1].set_xticks(dec.decile)
ax[1].set_xlabel(f"Groups of 10% of people, ranked by the {bestm} (1 = most changed)")
ax[1].set_ylabel("Extra visits per 100 people shown the offer")
ax[1].grid(axis="y", color="#ececec", lw=0.6)
for a in ax:
    a.spines[["top", "right"]].set_visible(False)
fig.text(0.02, 0.94, "Spend the launch budget on people the offer changes", fontsize=14, fontweight="bold")
fig.text(0.02, 0.875, f"Showing the offer to the top 30% ranked by the model wins {s30:.0%} of all extra visits. "
         f"Test data: {s['test_rows']:,} people.", fontsize=9.5, color="#4a4a4a")
fig.text(0.02, 0.02, "Source: Criteo uplift dataset v2.1, official 10% sample from scikit-uplift (CC BY-NC-SA 4.0): real advertising "
         "tests with a random held-out group. Models built with CausalML. Public data only, not Uber data.",
         fontsize=6.5, color="#6b6b6b")
fig.savefig(f"{out}/uplift_chart.png", facecolor="white")
print("saved", f"{out}/uplift_chart.png")
