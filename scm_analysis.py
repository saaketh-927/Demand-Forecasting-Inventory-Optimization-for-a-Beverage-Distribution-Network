"""
Demand Forecasting & Inventory Optimization for a Beverage Distribution Network
Input : train.csv  (columns: date, store, item, sales)  -- Kaggle "Store Item Demand Forecasting Challenge"
Output: ./output/*.csv (load these into Power BI) and ./output/charts/*.png

Run:  python scm_analysis.py
"""
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import norm
from statsmodels.tsa.holtwinters import ExponentialSmoothing

warnings.filterwarnings("ignore")

# ------------------------------------------------------------------
# 0. ASSUMPTIONS  (state every one of these in your README)
# ------------------------------------------------------------------
DATA_FILE = "train.csv"
TEST_DAYS = 90              # last 90 days held out for testing
LEAD_TIME = 7               # days from placing an order to receiving it
ORDER_COST = 500            # INR per order placed
HOLDING_RATE = 0.20         # yearly holding cost = 20% of unit price
SERVICE_LEVEL = {"A": 0.98, "B": 0.95, "C": 0.90}   # target service level by ABC class
MAX_COVER_DAYS = 14         # storage/shelf-life cap: never order more than 14 days of demand at once
RNG_SEED = 42               # makes the assumed unit prices reproducible

OUT = "output"
CHARTS = os.path.join(OUT, "charts")
os.makedirs(CHARTS, exist_ok=True)

# ------------------------------------------------------------------
# 1. LOAD + CLEAN
# ------------------------------------------------------------------
df = pd.read_csv(DATA_FILE, parse_dates=["date"])
df = df.dropna().drop_duplicates()
df = df[df["sales"] >= 0]
df["sku"] = "S" + df["store"].astype(str).str.zfill(2) + "-I" + df["item"].astype(str).str.zfill(2)
print(f"Rows: {len(df):,} | Series (store x item): {df['sku'].nunique()} | "
      f"{df['date'].min().date()} to {df['date'].max().date()}")

# the dataset has no prices -> assume a unit price per item (INR), same across stores
rng = np.random.default_rng(RNG_SEED)
price = pd.Series(rng.uniform(20, 120, df["item"].nunique()).round(0),
                  index=sorted(df["item"].unique()), name="unit_price")
df["unit_price"] = df["item"].map(price)

# ------------------------------------------------------------------
# 2. EXPLORATORY ANALYSIS (charts for the README / dashboard)
# ------------------------------------------------------------------
monthly = df.set_index("date")["sales"].resample("MS").sum()
plt.figure(figsize=(9, 4)); monthly.plot()
plt.title("Total monthly demand (units)"); plt.ylabel("Units"); plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "monthly_demand.png"), dpi=150); plt.close()

dow = df.groupby(df["date"].dt.day_name())["sales"].mean().reindex(
    ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
plt.figure(figsize=(7, 4)); dow.plot(kind="bar")
plt.title("Average daily demand by weekday"); plt.ylabel("Units"); plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "weekday_pattern.png"), dpi=150); plt.close()

# ------------------------------------------------------------------
# 3. TRAIN / TEST SPLIT
# ------------------------------------------------------------------
split_date = df["date"].max() - pd.Timedelta(days=TEST_DAYS - 1)
train = df[df["date"] < split_date]
test = df[df["date"] >= split_date]
piv_train = train.pivot(index="date", columns="sku", values="sales")
piv_test = test.pivot(index="date", columns="sku", values="sales")
skus = list(piv_test.columns)

# ------------------------------------------------------------------
# 4. FORECASTING: three models compared per series
#    naive (seasonal) | 28-day moving average | Holt-Winters
# ------------------------------------------------------------------
def fc_seasonal_naive(y, h):
    last_week = y[-7:]
    return np.tile(last_week, int(np.ceil(h / 7)))[:h]

def fc_moving_avg(y, h, window=28):
    return np.repeat(y[-window:].mean(), h)

def fc_holt_winters(y, h):
    try:
        m = ExponentialSmoothing(y[-730:], trend="add", damped_trend=True,
                                 seasonal="add", seasonal_periods=7).fit()
        return np.clip(m.forecast(h), 0, None)
    except Exception:
        return fc_seasonal_naive(y, h)

MODELS = {"Seasonal naive": fc_seasonal_naive,
          "Moving average (28d)": fc_moving_avg,
          "Holt-Winters": fc_holt_winters}

fc = {name: {} for name in MODELS}
for k, sku in enumerate(skus, 1):
    y = piv_train[sku].values.astype(float)
    for name, fn in MODELS.items():
        fc[name][sku] = fn(y, TEST_DAYS)
    if k % 100 == 0:
        print(f"  forecasted {k}/{len(skus)} series")

def wape(a, f):
    return np.abs(a - f).sum() / a.sum() * 100

def mape(a, f):
    mask = a > 0
    return np.mean(np.abs(a[mask] - f[mask]) / a[mask]) * 100

rows = []
for name in MODELS:
    actual = piv_test[skus].values
    pred = np.column_stack([fc[name][s] for s in skus])
    rows.append({"model": name, "MAPE_%": mape(actual, pred), "WAPE_%": wape(actual, pred)})
acc = pd.DataFrame(rows).round(2)
print("\nForecast accuracy on the held-out last", TEST_DAYS, "days:\n", acc.to_string(index=False))
acc.to_csv(os.path.join(OUT, "forecast_accuracy.csv"), index=False)
best_model = acc.sort_values("WAPE_%").iloc[0]["model"]
print("Best model:", best_model)

# forecast vs actual file (daily, best model) for Power BI
best_pred = pd.DataFrame({s: fc[best_model][s] for s in skus}, index=piv_test.index)
a_long = piv_test.reset_index().melt(id_vars="date", var_name="sku", value_name="actual")
f_long = best_pred.reset_index().melt(id_vars="date", var_name="sku", value_name="forecast")
fva = a_long.merge(f_long, on=["date", "sku"])
fva["store"] = fva["sku"].str[1:3].astype(int)
fva["item"] = fva["sku"].str[-2:].astype(int)
fva.to_csv(os.path.join(OUT, "forecast_vs_actual.csv"), index=False)

# ------------------------------------------------------------------
# 5. ABC - XYZ CLASSIFICATION (using training period only)
# ------------------------------------------------------------------
last_year = train[train["date"] >= train["date"].max() - pd.Timedelta(days=364)]
stats = (last_year.groupby("sku")
         .agg(mean_demand=("sales", "mean"), std_demand=("sales", "std"),
              total_units=("sales", "sum"), unit_price=("unit_price", "first"),
              store=("store", "first"), item=("item", "first"))
         .reset_index())
stats["revenue"] = stats["total_units"] * stats["unit_price"]
stats = stats.sort_values("revenue", ascending=False)
stats["cum_share"] = stats["revenue"].cumsum() / stats["revenue"].sum()
stats["ABC"] = np.where(stats["cum_share"] <= 0.80, "A",
                        np.where(stats["cum_share"] <= 0.95, "B", "C"))
stats["CV"] = stats["std_demand"] / stats["mean_demand"]
q1, q2 = stats["CV"].quantile([1/3, 2/3])   # tertiles: X = most stable, Z = most variable
stats["XYZ"] = np.where(stats["CV"] <= q1, "X", np.where(stats["CV"] <= q2, "Y", "Z"))
stats["class"] = stats["ABC"] + stats["XYZ"]
print("\nABC counts:", stats["ABC"].value_counts().to_dict(),
      "| XYZ counts:", stats["XYZ"].value_counts().to_dict())

# ------------------------------------------------------------------
# 6. INVENTORY POLICY: safety stock, reorder point, EOQ
#    mu = mean daily demand forecast (best model) for the test horizon
#    sigma = std of daily forecast error measured on the last 90 TRAINING days
# ------------------------------------------------------------------
val_days = 90
sigma = {}
for sku in skus:
    y = piv_train[sku].values.astype(float)
    hist, val = y[:-val_days], y[-val_days:]
    f = MODELS[best_model](hist, val_days)
    sigma[sku] = np.std(val - f)

stats = stats.set_index("sku").loc[skus].copy()
stats["mu_forecast"] = [fc[best_model][s].mean() for s in skus]
stats["sigma_error"] = [sigma[s] for s in skus]
stats["z"] = stats["ABC"].map(lambda c: norm.ppf(SERVICE_LEVEL[c]))
stats["safety_stock"] = np.ceil(stats["z"] * stats["sigma_error"] * np.sqrt(LEAD_TIME))
stats["reorder_point"] = np.ceil(stats["mu_forecast"] * LEAD_TIME + stats["safety_stock"])
annual_demand = stats["mu_forecast"] * 365
holding = HOLDING_RATE * stats["unit_price"]
stats["EOQ_raw"] = np.sqrt(2 * annual_demand * ORDER_COST / holding)
stats["EOQ"] = np.ceil(np.minimum(stats["EOQ_raw"], stats["mu_forecast"] * MAX_COVER_DAYS))

# ------------------------------------------------------------------
# 7. SIMULATION: baseline policy vs optimized policy on the held-out days
#    Baseline : reorder when stock position <= lead-time demand (NO safety stock),
#               order 7 days of average demand each time (a simple rule-of-thumb)
#    Optimized: reorder point with safety stock by ABC class, order EOQ
#    Unmet demand is treated as lost sales.
# ------------------------------------------------------------------
actual = piv_test[skus].values          # (days, series)
mu = stats["mu_forecast"].values

def simulate(rop, q):
    n = len(skus)
    on_hand = rop + q                    # start fully stocked
    pipeline = np.zeros((LEAD_TIME + 1, n))   # orders arriving in k days
    total_demand = filled = 0.0
    stockout_days = 0
    inv_sum = 0.0
    for d in range(actual.shape[0]):
        on_hand = on_hand + pipeline[0]
        pipeline = np.roll(pipeline, -1, axis=0); pipeline[-1] = 0
        dem = actual[d]
        sold = np.minimum(on_hand, dem)
        stockout_days += int((dem > on_hand).sum())
        total_demand += dem.sum(); filled += sold.sum()
        on_hand = on_hand - sold
        position = on_hand + pipeline.sum(axis=0)
        need = position <= rop
        pipeline[LEAD_TIME] += np.where(need, q, 0)
        inv_sum += on_hand.sum()
    return {"fill_rate_%": filled / total_demand * 100,
            "stockout_day_rate_%": stockout_days / (actual.shape[0] * n) * 100,
            "avg_inventory_units": inv_sum / actual.shape[0]}

base_rop = np.ceil(mu * LEAD_TIME)
base_q = np.ceil(mu * 7)
opt_rop = stats["reorder_point"].values
opt_q = stats["EOQ"].values

res_base = simulate(base_rop, base_q)
res_opt = simulate(opt_rop, opt_q)
sim = pd.DataFrame([res_base, res_opt], index=["Baseline (no safety stock)", "Optimized (ABC service levels + EOQ)"])
sim.index.name = "policy"
sim = sim.round(2)
print("\nSimulation results on the held-out", TEST_DAYS, "days:\n", sim.to_string())
inv_change = (res_opt["avg_inventory_units"] / res_base["avg_inventory_units"] - 1) * 100
print(f"Average inventory change vs baseline: {inv_change:+.1f}%")
sim.to_csv(os.path.join(OUT, "simulation_results.csv"))

# ------------------------------------------------------------------
# 8. EXPORT FILES FOR POWER BI
# ------------------------------------------------------------------
export = stats.reset_index()[["sku", "store", "item", "unit_price", "mean_demand", "CV",
                              "revenue", "ABC", "XYZ", "class", "mu_forecast", "sigma_error",
                              "safety_stock", "reorder_point", "EOQ"]]
export.round(2).to_csv(os.path.join(OUT, "abc_xyz_policy.csv"), index=False)

matrix = export.pivot_table(index="ABC", columns="XYZ", values="sku", aggfunc="count", fill_value=0)
print("\nABC-XYZ matrix (count of SKUs):\n", matrix)
matrix.to_csv(os.path.join(OUT, "abc_xyz_matrix.csv"))

# one chart: forecast vs actual for the top revenue SKU
top = stats["revenue"].idxmax()
plt.figure(figsize=(9, 4))
plt.plot(piv_test.index, piv_test[top], label="Actual")
plt.plot(piv_test.index, best_pred[top], label=f"Forecast ({best_model})")
plt.title(f"Forecast vs actual: {top}"); plt.legend(); plt.tight_layout()
plt.savefig(os.path.join(CHARTS, "forecast_vs_actual_top_sku.png"), dpi=150); plt.close()
print("\nDone. Files are in ./output")
