# Spend a lean launch budget only on people the offer changes

A public-data case study for a same-day courier launch. A launch offer shown to everyone pays for many people who would act anyway, or never will. Uplift models rank people by how much the offer changes their behaviour, so the budget goes where it wins extra customers.

Public data only. No Uber data and no claim about Uber's own numbers.

![Capture curves and extra visits by group](outputs/uplift_chart.png)

## Results

Test set: 419,389 people (30% of the data, never used in training).

- The 30% of people the model ranked highest hold **84%** of all extra visits on the main split, and **75%** on each of three repeat splits (`code/repeat_splits.py`).
- The top 10% hold about half of all extra visits. The most changed group gives 5.6 extra visits per 100 people, against about 1 on average.
- The middle 40% of people show close to zero extra visits.
- Best model: T-learner (Qini 0.307; X-learner 0.289; uplift random forest 0.293).
- Purchases: the top 30% hold 64% to 73% of extra purchases. Purchases are rare (about 0.3%), so this is less certain.

Example money figures (EUR 0.05 to reach a person, EUR 2 per extra visit; examples only): offering to everyone in the test set loses about EUR 12,360, offering to the top 15% gains about EUR 2,720.

## Data

Criteo uplift dataset v2.1, official 10% sample distributed with the scikit-uplift toolkit (`criteo10.csv.gz`, 1,397,960 rows; `sklift.datasets.fetch_criteo(percent10=True)` downloads the same file and checks its fingerprint). Real advertising tests with a random held-out group (85% shown ads, 15% held back), with visit and conversion outcomes. Licence CC BY-NC-SA 4.0. Cite: Diemert et al., "A Large Scale Benchmark for Uplift Modeling", AdKDD 2018.

The data file is not stored in this repository. Put it in `data/`.

## Method

1. Average effect of the ads on visits and conversions over the whole file (DuckDB).
2. 70% training, 30% test, random split.
3. Three uplift models with CausalML, Uber's open-source library: T-learner and X-learner with LightGBM, and an uplift random forest.
4. On the test set: AUUC and Qini scores, share of all extra visits won by targeting the top 5% to 100%, and uplift by group of 10%, all measured against the random held-back group.
5. Value formula: (extra visits x value per visit) - (people reached x cost per person), to choose how far down the ranking to spend.

## Run

```
pip install causalml "scikit-learn<1.8" lightgbm duckdb pandas matplotlib
python3 code/uplift.py data/criteo10.csv.gz outputs 1400000
python3 code/repeat_splits.py
```

`uplift.py` writes `summary.json`, `deciles.csv`, `capture_curves.csv` and calls `make_chart.py` for `uplift_chart.png`.

## Limits

- Online ad data, not delivery data: it shows the method on real test data, not courier results.
- The 12 features are anonymous, so the study can't say which kind of person responds.
- The lowest-ranked 10% still show about 1 extra visit per 100: frequent visitors that the model ranks too low.
- Money figures are examples.
