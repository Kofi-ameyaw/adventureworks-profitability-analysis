# AdventureWorks Bike Sales: Profitability & Performance Analytics

An end-to-end data analytics study of what drives bike product profitability and sales performance at **AdventureWorks**, a global bicycle manufacturer and retailer. The project moves from a raw dimensional data warehouse extract to statistical inference, predictive modelling, and unsupervised segmentation, and translates each result into an executive recommendation.

Completed as the capstone for the **Master of Data Analytics (DAMO-699)** at the University of Niagara Falls, Winter 2026.

## About this repository

The capstone was a four-person group project. This repository contains **my own analysis contribution**, the Python pipeline covering data cleaning, statistical testing, forecasting, and clustering, published here so the technical work can be reviewed. The written report, poster, and presentation were joint deliverables and are not included. Full team credits will be added with my teammates' agreement.

Author of this code and repository: **Kofi Ameyaw**.

## The question

AdventureWorks captures millions of transactional records but struggles to turn them into integrated, actionable insight about its bike division. This is a data *utilisation* problem, not a data *scarcity* one. The study asks which levers actually move profitability, and which only appear to.

## What was analysed

The analysis works on a bike-only slice of the AdventureWorksDW warehouse: **15,205 transactions** across three subcategories (Mountain, Road, and Touring Bikes), enriched with geography, time, pricing, cost, and customer-demographic dimensions. Profit margin is the central derived metric:

```python
ProfitMargin = (SalesAmount - TotalProductCost) / SalesAmount
```

## Research questions and headline findings

**RQ1 — Subcategory profitability.** Mountain Bikes carry the highest average profit margin at **45%**, seven points above Road and Touring Bikes (both 38%). The difference is highly significant with a large effect size (Kruskal-Wallis H = 10,147.7, p < 0.001, ε² = 0.667), so subcategory alone explains roughly two-thirds of the rank-variance in margin. This is the single most consequential result. Road Bikes still generate the largest total revenue ($14.5M) on volume.

**RQ2 — Geographic performance.** Margins differ significantly across the six territories (H = 58.1, p < 0.001), but the effect size is **very small** (ε² = 0.004), meaning territory explains under 1% of margin variance. Statistically real, practically trivial. The US and Canada lead on absolute sales.

**RQ3 — Seasonality.** Monthly sales volume fluctuates significantly (H = 69.7, p < 0.001), with December the highest ($3.1M) and February the lowest ($1.7M), but profit *margins* stay statistically stable across months (H = 12.7, p = 0.31). Seasonality is a volume story, not a margin story.

**RQ4 — Pricing and cost drivers.** OLS with HC3 robust standard errors confirms the **cost-to-price ratio is the dominant margin driver** (negative relationship, as cost rises relative to price, margin falls). Product weight is a secondary signal.

**RQ5 — Forecasting.** A RidgeCV model (lag features, rolling averages, cyclical month encoding) on a 6-month holdout reached MAE $16,790, but did **not** beat the naive Lag1 baseline (MAE $16,182) overall, so H0 was not rejected. The interpretation matters: last month explains ~77% of next month's demand (strong autocorrelation). Segment-level analysis showed the model **does** help where it counts, cutting Mountain Bike forecast MAE by 21% ($18,468 vs $23,230).

**RQ6 — Product clustering.** K-Means on 88 bike products found **eight distinct segments** (optimal k = 8, silhouette = 0.807), validated by one-way ANOVA (F > 386, p < 0.001 across all key metrics).

## Methods

Data cleaning and validation pipeline · descriptive statistics · assumption testing (Shapiro-Wilk, Levene) · Kruskal-Wallis with ε² effect sizes · Tukey HSD and Bonferroni-corrected post-hoc comparisons · OLS regression with HC3 robust standard errors and VIF multicollinearity checks · RidgeCV time-series forecasting with engineered lag/rolling/cyclical features · K-Means clustering with silhouette selection, PCA visualisation, and ANOVA validation.

## Tech stack

Python — pandas, NumPy, statsmodels, scikit-learn, scipy, matplotlib, seaborn.

## Repository structure

```
code/
  capstone_analysis.py     Full analysis: cleaning, statistical tests, forecasting, clustering
data/
  README.md                How to obtain the dataset and the columns used (data not bundled, see below)
```

## Running it

```bash
python3 -m venv venv
source venv/bin/activate
pip install pandas numpy statsmodels scikit-learn scipy matplotlib seaborn

# Supply the dataset first (see data/README.md), then run from the repository root
python code/capstone_analysis.py
```

## A note on the data

The dataset is derived from Microsoft's publicly available **AdventureWorksDW** sample data warehouse, extracted via a SQL Server view joining the relevant fact and dimension tables and filtered to bike products. It contains no real customer information. The raw CSV is not bundled here because of its size; `data/README.md` explains how to obtain it.

---

Kofi Arkoh Ameyaw, 2026
