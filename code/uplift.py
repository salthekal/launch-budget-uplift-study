"""Spend a lean launch budget only on people the offer changes.
Uplift models (Uber's open-source CausalML) on the public Criteo uplift dataset v2.1
(13,979,592 users from real advertising tests with a random held-out group; CC BY-NC-SA 4.0).
Usage: python3 uplift.py <criteo-research-uplift-v2.1.csv.gz> <out_dir> [sample_rows]
Example cost and value figures below are assumptions to show the method, not real costs."""
import sys, json, time
import numpy as np, pandas as pd, duckdb
from lightgbm import LGBMClassifier
from causalml.inference.meta import BaseTClassifier, BaseXClassifier
from causalml.inference.tree import UpliftRandomForestClassifier
from causalml.metrics import auuc_score, qini_score
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt

src, out = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 3_000_000
FEATS = [f"f{i}" for i in range(12)]
OUTCOME = "visit"            # main outcome; conversion reported too
COST_PER_USER = 0.05         # example: cost of showing the offer to one person (EUR)
VALUE_PER_VISIT = 2.00       # example: value of one extra visit (EUR)
rng = 42

con = duckdb.connect()
con.execute(f"CREATE VIEW d AS SELECT * FROM read_csv_auto('{src}')")
full = con.execute("""SELECT COUNT(*) n, AVG(treatment) tr,
  AVG(CASE WHEN treatment=1 THEN visit END) vt, AVG(CASE WHEN treatment=0 THEN visit END) vc,
  AVG(CASE WHEN treatment=1 THEN conversion END) ct, AVG(CASE WHEN treatment=0 THEN conversion END) cc FROM d""").df().iloc[0]
print(full.to_dict())
df = con.execute(f"SELECT * FROM d USING SAMPLE reservoir({N} ROWS) REPEATABLE ({rng})").df()
df = df.sample(frac=1, random_state=rng).reset_index(drop=True)
cut = int(len(df)*0.7); tr, te = df.iloc[:cut], df.iloc[cut:].copy()
X, T, Y = tr[FEATS].values, tr.treatment.values, tr[OUTCOME].values
lgb = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=200, verbose=-1, random_state=rng)

models, t0 = {}, time.time()
t = BaseTClassifier(learner=LGBMClassifier(**lgb), control_name=0); t.fit(X, T, Y)
models["T-learner"] = lambda Z: t.predict(Z).ravel()
x = BaseXClassifier(outcome_learner=LGBMClassifier(**lgb), effect_learner=__import__("lightgbm").LGBMRegressor(**lgb), control_name=0)
p = np.full(len(T), T.mean()); x.fit(X, T, Y, p=p)
models["X-learner"] = lambda Z: x.predict(Z, p=np.full(len(Z), T.mean())).ravel()
sub = tr.sample(n=min(400_000, len(tr)), random_state=rng)
rf = UpliftRandomForestClassifier(n_estimators=50, max_depth=8, min_samples_leaf=500, control_name="0", random_state=rng)
rf.fit(sub[FEATS].values, sub.treatment.astype(str).values, sub[OUTCOME].values)
models["Uplift forest"] = lambda Z: rf.predict(Z).ravel()
print("trained in", round(time.time()-t0), "s")

def capture(score, d, y):
    o = d.assign(s=score).sort_values("s", ascending=False).reset_index(drop=True)
    n = len(o); rows = []
    for k in np.arange(0.05, 1.0001, 0.05):
        top = o.iloc[:int(n*k)]
        rt, rc = top.loc[top.treatment==1, y].mean(), top.loc[top.treatment==0, y].mean()
        rows.append((round(k,2), len(top), (rt-rc)*len(top)))
    c = pd.DataFrame(rows, columns=["share_targeted","people","extra"])
    c["share_of_all_extra"] = c.extra / c.extra.iloc[-1]
    return c, o

results, curves = {}, {}
for name, f in models.items():
    te["s_"+name] = f(te[FEATS].values)
eval_df = te[["treatment", OUTCOME, "conversion"]+[c for c in te if c.startswith("s_")]].rename(columns=lambda c: c[2:] if c.startswith("s_") else c)
a = auuc_score(eval_df.drop(columns=["conversion"]), outcome_col=OUTCOME, treatment_col="treatment", normalize=True)
q = qini_score(eval_df.drop(columns=["conversion"]), outcome_col=OUTCOME, treatment_col="treatment", normalize=True)
for name in models:
    c, o = capture(te["s_"+name].values, te, OUTCOME); curves[name] = c
    cc, _ = capture(te["s_"+name].values, te, "conversion")
    c["value"] = VALUE_PER_VISIT*c.extra - COST_PER_USER*c.people
    best = c.loc[c.value.idxmax()]
    results[name] = dict(auuc=round(float(a[name]),4), qini=round(float(q[name]),4),
        extra_share_top30=round(float(c.loc[c.share_targeted==0.3,"share_of_all_extra"].iloc[0]),3),
        conv_extra_share_top30=round(float(cc.loc[cc.share_targeted==0.3,"share_of_all_extra"].iloc[0]),3),
        best_share_targeted=float(best.share_targeted), best_value_vs_all=round(float(best.value - c.value.iloc[-1]),1))
bestm = max(results, key=lambda m: results[m]["qini"])
c = curves[bestm]
# deciles for the best model
o = te.assign(s=te["s_"+bestm]).sort_values("s", ascending=False).reset_index(drop=True)
o["decile"] = (np.arange(len(o))*10//len(o))+1
dec = o.groupby("decile").apply(lambda g: pd.Series(dict(people=len(g),
    visit_treated=g.loc[g.treatment==1,OUTCOME].mean(), visit_control=g.loc[g.treatment==0,OUTCOME].mean()))).reset_index()
dec["uplift_points"] = (dec.visit_treated-dec.visit_control)*100
summary = dict(full_rows=int(full.n), treated_share=round(float(full.tr),3),
    full_visit_uplift_points=round(float((full.vt-full.vc)*100),3), full_conversion_uplift_points=round(float((full.ct-full.cc)*100),4),
    sample_rows=len(df), test_rows=len(te), outcome=OUTCOME, best_model=bestm, models=results,
    assumptions=dict(cost_per_user_eur=COST_PER_USER, value_per_extra_visit_eur=VALUE_PER_VISIT))
json.dump(summary, open(f"{out}/summary.json","w"), indent=2); dec.to_csv(f"{out}/deciles.csv", index=False)
pd.concat({m: curves[m] for m in curves}).to_csv(f"{out}/capture_curves.csv")
print(json.dumps(summary, indent=2)); print(dec.round(4).to_string())

import subprocess, os
subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "make_chart.py"), out], check=True)
