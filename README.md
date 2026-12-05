# Demand Forecasting & Inventory Optimization for a Beverage Distribution Network

An end-to-end supply chain analytics project: forecast demand, classify products, set reorder policies, test them
in a simulation, and present the results in an interactive Power BI dashboard.

## Problem
A distributor with 10 stores and 50 products (500 store-product combinations, called SKUs) must keep shelves stocked
without tying up cash in excess inventory. This project answers three questions:
1. How accurately can demand be forecast?
2. Which products deserve the tightest inventory control?
3. What reorder policy balances service level against stock held?

## Data
Kaggle "Store Item Demand Forecasting Challenge": daily unit sales, 10 stores x 50 items, 2013-2017.
The dataset has no prices, so unit prices (INR 20-120 per item) were **assumed**. All revenue figures below are
therefore illustrative, not real.

## Method
1. **Cleaning and exploration (Python):** removed duplicates and invalid rows; studied trend, weekday pattern and seasonality.
2. **Forecasting:** compared seasonal naive, 28-day moving average and Holt-Winters on a held-out final 90 days (Oct-Dec 2017).
3. **ABC-XYZ classification:** ABC by revenue share (A = top 80%, B = next 15%, C = last 5%); XYZ by demand variability (coefficient of variation, split into tertiles; X = most stable).
4. **Inventory policy:** safety stock from target service level by ABC class (A 98%, B 95%, C 90%) and forecast error over the 7-day lead time; reorder point = lead-time demand + safety stock; order quantity = EOQ capped at 14 days of demand.
5. **Simulation:** baseline policy (no safety stock, order 7 days of demand) vs optimized policy, replayed day by day over the 90 test days; unmet demand treated as lost sales.
6. **Power BI dashboard:** four pages (overview, ABC-XYZ, inventory policy, policy comparison).

## Key Results
| Metric | Result |
|---|---|
| Forecast accuracy (1 - WAPE) | **81.97%** (WAPE 18.03%) on the last 90 days |
| Forecast bias | **+10.13%** (forecast above actual) |
| Fill rate, optimized policy | **99.58%** |
| Fill rate, baseline policy | 97.14% |
| Stock-out day rate (baseline / optimized) | 5.54% / 1.07% (about 81% fewer) |
| Average inventory (baseline / optimized) | 124,417 / 259,788 units (+108.8%) |
| Best forecast model | Holt-Winters (weekly seasonality, damped trend) |

**ABC-XYZ matrix (number of SKUs)**

| | X (stable) | Y | Z (variable) | Total |
|---|---|---|---|---|
| **A** | 135 | 114 | 39 | 288 |
| **B** | 30 | 42 | 58 | 130 |
| **C** | 2 | 10 | 70 | 82 |
| **Total** | 167 | 166 | 167 | 500 |

Class A (58% of SKUs) generates 79.9% of assumed revenue (INR 142.75M), class B 15.1% (INR 26.91M) and class C 5.0% (INR 8.92M),
a typical Pareto pattern.

## Findings
- **Revenue is concentrated:** 288 A-class SKUs carry about 80% of revenue, so tight forecasting and higher service levels are worth the most there.
- **Variability rises as importance falls:** 70 of the 82 C-class SKUs are also Z (most variable), so they suit lean stock and lower service levels.
- **The model over-forecasts the winter decline:** actual demand falls in December while the forecast keeps rising, which explains the +10% bias. The model captures weekly seasonality but not the yearly cycle.
- **Safety stock scales with demand and variability:** the scatter plot shows higher-demand SKUs need more buffer, and A-class SKUs hold more per unit of demand because of the 98% target.
- **Cost of service:** the optimized policy lifts fill rate from 97.14% to 99.58% and cuts stock-out days by about 81%, but average inventory more than doubles (+108.8%). Service gains are expensive; the next step is a sensitivity analysis to find the service level where extra stock stops paying off.
- **Strong demand patterns:** demand follows a clear yearly cycle (summer peak, winter trough) on a rising trend, and a weekly cycle (Monday lowest at about 41 units, Sunday highest at about 62).

## Exploratory Analysis
![Monthly demand](images/monthly_demand.png)
![Weekday pattern](images/weekday_pattern.png)
![Forecast vs actual for the highest-revenue SKU](images/forecast_vs_actual_top_sku.png)

The forecast tracks the weekly rhythm well, but from late November it runs above actual demand because the model has no yearly seasonality.

## Dashboard Screenshots
![Overview](images/01_overview.png)
![ABC-XYZ analysis](images/02_abc_xyz.png)
![Inventory policy](images/03_inventory_policy.png)
![Policy comparison](images/04_policy_comparison.png)

## Assumptions
Lead time 7 days | order cost INR 500 | holding cost 20% of unit price per year | unit prices assumed | order quantity capped at 14 days of demand | unmet demand is lost (not backordered).

## Limitations
- Prices, costs and lead time are assumptions, not real data.
- The 14-day cap on order quantity was binding for the SKUs inspected, so order quantities effectively equal 14 days of forecast demand rather than the unconstrained EOQ.
- Forecasts ignore yearly seasonality, causing over-forecasting in the declining winter months.
- A single fixed lead time with no supplier delays, and no shelf life or storage constraints.
- The simulation covers one 90-day window, so results are indicative, not guaranteed.

## Future Work
Add yearly seasonality (SARIMA or Prophet), test variable lead times, run a sensitivity analysis on service levels, and add
transport and warehouse constraints.

## How to Run
```
pip install pandas numpy scipy statsmodels matplotlib
python scm_analysis.py
```
Place `train.csv` (from Kaggle) next to `scm_analysis.py`. Outputs are written to `output/` and loaded into the Power BI file.

## Tools
Python (pandas, NumPy, SciPy, statsmodels, Matplotlib), SQL, Power BI (DAX).
