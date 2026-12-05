# Builds a SYNTHETIC file with the same columns as the Kaggle train.csv (date, store, item, sales)
# ONLY to test the pipeline. Never report results from this file.
import numpy as np, pandas as pd
rng = np.random.default_rng(0)
dates = pd.date_range("2013-01-01", "2017-12-31")
rows = []
for s in range(1, 11):
    for i in range(1, 51):
        base = rng.uniform(10, 60) * (0.8 + 0.04 * s)
        dow = np.array([0.8, 0.85, 0.9, 0.95, 1.1, 1.3, 1.2])[dates.dayofweek]
        yr = 1 + 0.25 * np.sin(2 * np.pi * (dates.dayofyear - 100) / 365)
        trend = 1 + 0.0002 * np.arange(len(dates))
        sales = rng.poisson(base * dow * yr * trend)
        rows.append(pd.DataFrame({"date": dates, "store": s, "item": i, "sales": sales}))
pd.concat(rows).to_csv("train.csv", index=False)
