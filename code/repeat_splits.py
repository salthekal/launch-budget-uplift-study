import numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from lightgbm import LGBMClassifier
from causalml.inference.meta import BaseTClassifier
df = pd.read_csv("data/criteo10.csv.gz")
F = [f"f{i}" for i in range(12)]
lgb = dict(n_estimators=300, learning_rate=0.05, num_leaves=63, min_child_samples=200, verbose=-1)
for seed in [1, 2, 3]:
    rng = np.random.default_rng(seed); m = rng.random(len(df)) < 0.7
    tr, te = df[m], df[~m]
    t = BaseTClassifier(learner=LGBMClassifier(**lgb), control_name=0)
    t.fit(tr[F].values, treatment=tr.treatment.values, y=tr.visit.values)
    u = t.predict(te[F].values).ravel()
    te = te.assign(u=u).sort_values("u", ascending=False)
    def extra(d):
        a = d[d.treatment == 1].visit.mean(); b = d[d.treatment == 0].visit.mean()
        return (a - b) * len(d)
    tot = extra(te); top = extra(te.iloc[: int(0.3 * len(te))]); top10 = extra(te.iloc[: int(0.1 * len(te))])
    print(seed, "top30 share", round(top / tot, 3), "top10 share", round(top10 / tot, 3))
