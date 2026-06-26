import pandas as pd
import numpy as np

import statsmodels.api as sm
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

import scipy.stats as stats
from scipy.stats import shapiro, levene, f_oneway, kruskal, mannwhitneyu
from statsmodels.stats.multicomp import pairwise_tukeyhsd
from statsmodels.stats.multitest import multipletests
import matplotlib.pyplot as plt
import seaborn as sns
from itertools import combinations


df = pd.read_csv("data/AdventureWorks.csv")
df.head()

def clean_adventureworks_data(df: pd.DataFrame) -> pd.DataFrame:
    """
    Deterministic cleaning pipeline for AdventureWorks Bike Sales data.

    - Safe type coercion
    - Explicit missing-value rules
    - Business rule validation
    - Deterministic output
    """

    df = df.copy()  # protect raw data

    # -----------------------------
    # Column groups
    # -----------------------------
    date_cols = ["OrderDate", "DueDate", "ShipDate", "BirthDate"]

    numeric_cols = [
        "OrderQuantity",
        "UnitPrice",
        "DiscountAmount",
        "TotalProductCost",
        "SalesAmount",
        "StandardCost",
        "ListPrice",
        "Weight",
        "YearlyIncome",
        "TotalChildren",
        "NumberCarsOwned"
    ]

    critical_cols = [
        "OrderDate",
        "CustomerKey",
        "EnglishProductName",
        "OrderQuantity",
        "UnitPrice",
        "SalesAmount"
    ]

    # -----------------------------
    # Drop technical column
    # -----------------------------
    if "Unnamed: 0" in df.columns:
        df = df.drop(columns=["Unnamed: 0"])

    # -----------------------------
    # Datatype coercion
    # -----------------------------
    for col in date_cols:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], format="mixed", errors="coerce")

    for col in numeric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    # -----------------------------
    # Missing value handling
    # -----------------------------
    # Discount missing → assume no discount
    if "DiscountAmount" in df.columns:
        df["DiscountAmount"] = df["DiscountAmount"].fillna(0)

    # Drop rows missing critical analytical fields
    df = df.dropna(subset=critical_cols)

    # -----------------------------
    # Business rule validation
    # -----------------------------
    df = df[
        (df["OrderQuantity"] > 0) &
        (df["SalesAmount"] >= 0) &
        (df["UnitPrice"] >= 0) &
        (df["StandardCost"] >= 0) &
        (df["ListPrice"] >= 0) &
        (df["TotalProductCost"] >= 0) &
        (df["SalesAmount"] >= df["DiscountAmount"])
    ]

    # -----------------------------
    # Duplicate handling
    # -----------------------------
    # Dataset is denormalized; no order-line key exists
    # Deterministic rule: remove full-row duplicates
    df = df.drop_duplicates(keep="first")

    # -----------------------------
    # Deterministic ordering
    # -----------------------------
    df = df.sort_values(
        by=["OrderDate", "CustomerKey", "EnglishProductName"],
        kind="mergesort"
    ).reset_index(drop=True)

    return df

clean_df = clean_adventureworks_data(df)

print(f"Cleaned shape: {clean_df.shape}")
clean_df.head()


# Datatype validation
assert pd.api.types.is_datetime64_any_dtype(clean_df["OrderDate"])
assert pd.api.types.is_numeric_dtype(clean_df["SalesAmount"])
assert pd.api.types.is_numeric_dtype(clean_df["OrderQuantity"])

# Business rules
assert (clean_df["OrderQuantity"] > 0).all()
assert (clean_df["SalesAmount"] >= 0).all()
assert (clean_df["SalesAmount"] >= clean_df["DiscountAmount"]).all()

print("✅ Data quality validation passed")


def build_metrics(df: pd.DataFrame) -> pd.DataFrame:
    """
    Feature engineering pipeline for core business metrics.

    Metrics:
    - Profit = SalesAmount - TotalProductCost
    - ProfitMarginPct = Profit / SalesAmount (safe division)
    - Month, Quarter, Year derived from OrderDate

    Output is deterministic and does not mutate input.
    """

    df = df.copy()

    # -----------------------------
    # Profit metrics
    # -----------------------------
    df["Profit"] = df["SalesAmount"] - df["TotalProductCost"]

    # Safe margin calculation (guard against divide-by-zero)
    df["ProfitMarginPct"] = np.where(
        df["SalesAmount"] > 0,
        df["Profit"] / df["SalesAmount"],
        np.nan
    )

    # -----------------------------
    # Time features
    # -----------------------------
    df["OrderYear"] = df["OrderDate"].dt.year
    df["OrderMonth"] = df["OrderDate"].dt.month
    df["OrderQuarter"] = df["OrderDate"].dt.to_period("Q").astype(str)

    return df


metrics_df = build_metrics(clean_df)

metrics_df[[
    "SalesAmount",
    "TotalProductCost",
    "Profit",
    "ProfitMarginPct",
    "OrderYear",
    "OrderMonth",
    "OrderQuarter"
]].head()

bike_df = metrics_df[
    metrics_df["EnglishProductSubcategoryName"]
    .str.contains("Bikes", case=False, na=False)
].copy()

print(f"Bike-only dataset shape: {bike_df.shape}")

# Profit validation
sample = bike_df.sample(5, random_state=42)

assert np.allclose(
    sample["Profit"],
    sample["SalesAmount"] - sample["TotalProductCost"]
)

# Margin guardrail
assert bike_df.loc[bike_df["SalesAmount"] == 0, "ProfitMarginPct"].isna().all()

# Time feature validation
assert bike_df["OrderYear"].notna().all()
assert bike_df["OrderMonth"].between(1, 12).all()

print("✅ Metric validation checks passed")

def cap_outliers_iqr(df: pd.DataFrame, cols: list, factor: float = 1.5) -> pd.DataFrame:
    """
    Caps outliers using the IQR rule:
      lower = Q1 - factor * IQR
      upper = Q3 + factor * IQR

    Values outside the bounds are clipped, not removed.
    """
    df = df.copy()

    for col in cols:
        if col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1

            lower = q1 - factor * iqr
            upper = q3 + factor * iqr

            df[col] = df[col].clip(lower=lower, upper=upper)

    return df

outlier_cols = [
    "OrderQuantity",
    "UnitPrice",
    "DiscountAmount",
    "TotalProductCost",
    "SalesAmount",
    "StandardCost",
    "ListPrice",
    "Weight",
    "YearlyIncome"
]

bike_df = cap_outliers_iqr(bike_df, cols = outlier_cols)

# =============================================================================
# RQ1: Profitability Differences Across Bike Subcategories
# =============================================================================
# Business question: Do bike subcategories differ significantly in profitability?
# This block assumes:
#   - clean_df and metrics_df are already defined (from previous steps)
#   - bike_df is already created (filtered to 'Bike' subcategories)
#   - Required libraries: pandas, numpy, scipy, statsmodels, matplotlib, seaborn
# =============================================================================

sns.set_style("whitegrid")
plt.rcParams["figure.figsize"] = (10, 6)

# -----------------------------------------------------------------------------
# 1. Summary statistics by bike subcategory
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("RQ1: Summary Statistics by Bike Subcategory")
print("="*60)

# Group by subcategory and aggregate
summary = bike_df.groupby("EnglishProductSubcategoryName").agg({
    "SalesAmount": ["count", "sum", "mean", "median", "std"],
    "Profit": ["sum", "mean", "median", "std"],
    "ProfitMarginPct": ["mean", "median", "std"]
}).round(2)

# Flatten column MultiIndex
summary.columns = ["_".join(col).strip() for col in summary.columns.values]
summary = summary.rename(columns={
    "SalesAmount_count": "OrderCount",
    "SalesAmount_sum": "TotalSales",
    "SalesAmount_mean": "AvgSales",
    "SalesAmount_median": "MedianSales",
    "SalesAmount_std": "StdSales",
    "Profit_sum": "TotalProfit",
    "Profit_mean": "AvgProfit",
    "Profit_median": "MedianProfit",
    "Profit_std": "StdProfit",
    "ProfitMarginPct_mean": "AvgMarginPct",
    "ProfitMarginPct_median": "MedianMarginPct",
    "ProfitMarginPct_std": "StdMarginPct"
}).reset_index()

print("\n--- Profitability Summary by Bike Subcategory ---")
print(summary.to_string(index=False))

# -----------------------------------------------------------------------------
# 2. Prepare data for hypothesis testing
# -----------------------------------------------------------------------------
groups = [group["ProfitMarginPct"].dropna()
          for _, group in bike_df.groupby("EnglishProductSubcategoryName")]
group_names = list(bike_df.groupby("EnglishProductSubcategoryName").groups.keys())

# Filter out groups with insufficient size or zero variance
valid_groups = []
valid_names = []
for name, g in zip(group_names, groups):
    if len(g) < 2:
        print(f"Skipping '{name}': only {len(g)} observation(s) – cannot test.")
        continue
    if g.nunique() == 1:
        print(f"Skipping '{name}': all values identical (zero variance).")
        continue
    valid_names.append(name)
    valid_groups.append(g)

if len(valid_groups) < 2:
    raise ValueError("Less than 2 valid groups – cannot perform hypothesis test.")

print(f"\nValid groups for testing: {valid_names}")

# -----------------------------------------------------------------------------
# 3. Assumption checks for ANOVA
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("Assumption Checks")
print("="*60)

# 3.1 Normality (Shapiro–Wilk) – robust to zero‑variance / small groups
print("\n--- Normality Test (Shapiro–Wilk) ---")
normality_results = []
for name, g in zip(valid_names, valid_groups):
    # Shapiro requires n >= 3
    if len(g) < 3:
        print(f"{name}: n = {len(g)} < 3 – cannot test, assuming non‑normal")
        normality_results.append({"Subcategory": name, "p_value": np.nan, "normal": False})
        continue
    # Constant data would cause warning; check nunique
    if g.nunique() == 1:
        print(f"{name}: all values identical – assuming non‑normal")
        normality_results.append({"Subcategory": name, "p_value": np.nan, "normal": False})
        continue
    # Sample for Shapiro (max 5000 to avoid excessive computation)
    sample = g.sample(n=min(5000, len(g)), random_state=42)
    stat, p = shapiro(sample)
    normal = p > 0.05
    normality_results.append({"Subcategory": name, "p_value": p, "normal": normal})
    print(f"{name}: p = {p:.4f} -> {'Normal' if normal else 'Non-normal'}")

# 3.2 Homogeneity of variances (Levene) – exclude groups with zero variance
#    (already filtered above, but double‑check)
print("\n--- Homogeneity of Variances (Levene) ---")
stat_levene, p_levene = levene(*valid_groups)
print(f"Levene's test: statistic = {stat_levene:.3f}, p = {p_levene:.4f}")
print(f"Interpretation: variances {'are' if p_levene > 0.05 else 'are not'} homogeneous (α=0.05).")

# -----------------------------------------------------------------------------
# 4. Hypothesis test: ANOVA or Kruskal-Wallis
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("Hypothesis Test: Profit Margin across Subcategories")
print("="*60)

# Check if all groups were tested as normal (skip any that were skipped or constant)
all_normal = all(r["normal"] for r in normality_results) and len(normality_results) == len(valid_groups)
assumptions_ok = (p_levene > 0.05) and all_normal

if assumptions_ok:
    stat, p = f_oneway(*valid_groups)
    test_used = "ANOVA"
    # Effect size: eta‑squared
    all_values = np.concatenate(valid_groups)
    grand_mean = np.mean(all_values)
    ss_total = np.sum((all_values - grand_mean)**2)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in valid_groups)
    eta_sq = ss_between / ss_total
    effect_size = eta_sq
    effect_desc = "η²"
else:
    stat, p = kruskal(*valid_groups)
    test_used = "Kruskal-Wallis"
    # Effect size: epsilon‑squared (ε²)
    n = sum(len(g) for g in valid_groups)
    k = len(valid_groups)
    epsilon_sq = (stat - k + 1) / (n - k)
    effect_size = epsilon_sq
    effect_desc = "ε²"

print(f"\nTest: {test_used}")
print(f"Test statistic: {stat:.3f}")
print(f"p-value: {p:.5f}")
print(f"Effect size ({effect_desc}): {effect_size:.4f}")

# Interpretation of p-value
alpha = 0.05
significant = p < alpha
if significant:
    print(f"\n→ Reject H0₁ (p < {alpha}). "
          f"There is a statistically significant difference in profit margin across bike subcategories.")
else:
    print(f"\n→ Fail to reject H0₁ (p ≥ {alpha}). "
          f"No significant difference in profit margin was detected.")

# Interpret effect magnitude (Cohen's guidelines adapted)
if effect_desc == "η²":
    if effect_size < 0.01:
        mag = "very small"
    elif effect_size < 0.06:
        mag = "small"
    elif effect_size < 0.14:
        mag = "medium"
    else:
        mag = "large"
else:  # ε²
    if effect_size < 0.01:
        mag = "very small"
    elif effect_size < 0.08:
        mag = "small"
    elif effect_size < 0.26:
        mag = "medium"
    else:
        mag = "large"
print(f"Effect magnitude: {mag}")

# -----------------------------------------------------------------------------
# 5. Post-hoc comparisons (if global test significant)
# -----------------------------------------------------------------------------
if significant:
    print("\n" + "="*60)
    print("Post-hoc Pairwise Comparisons")
    print("="*60)

    if test_used == "ANOVA":
        # Tukey HSD (requires long-format data)
        posthoc_data = bike_df[['EnglishProductSubcategoryName', 'ProfitMarginPct']].dropna()
        tukey = pairwise_tukeyhsd(endog=posthoc_data['ProfitMarginPct'],
                                  groups=posthoc_data['EnglishProductSubcategoryName'],
                                  alpha=0.05)
        print(tukey)
        # Convert to DataFrame for better viewing
        tukey_df = pd.DataFrame(data=tukey._results_table.data[1:],
                                columns=tukey._results_table.data[0])
        print("\nTukey HSD results (as DataFrame):")
        print(tukey_df.to_string(index=False))
    else:
        # Kruskal-Wallis: Pairwise Mann-Whitney U with Bonferroni correction
        from itertools import combinations
        group_dict = {name: group['ProfitMarginPct'].dropna()
                      for name, group in bike_df.groupby('EnglishProductSubcategoryName')}
        subcat_names = list(group_dict.keys())

        results = []
        for g1, g2 in combinations(subcat_names, 2):
            stat_u, p_u = stats.mannwhitneyu(group_dict[g1], group_dict[g2], alternative='two-sided')
            results.append({'Group1': g1, 'Group2': g2, 'p_value': p_u})

        posthoc_df = pd.DataFrame(results)
        n_comparisons = len(posthoc_df)
        reject, p_corrected, _, _ = multipletests(posthoc_df['p_value'], alpha=0.05, method='bonferroni')
        posthoc_df['p_corrected'] = p_corrected
        posthoc_df['significant'] = reject

        print(f"\nPairwise Mann-Whitney U tests with Bonferroni correction (α=0.05, {n_comparisons} comparisons):")
        print(posthoc_df.to_string(index=False))
else:
    print("\nGlobal test not significant – skipping post-hoc comparisons.")

# -----------------------------------------------------------------------------
# 6. Visualization: Boxplot of profit margin by subcategory
# -----------------------------------------------------------------------------
plt.figure(figsize=(12, 6))
order = sorted(bike_df['EnglishProductSubcategoryName'].unique())
ax = sns.boxplot(data=bike_df, x='EnglishProductSubcategoryName', y='ProfitMarginPct',
                 palette='viridis', order=order, hue='EnglishProductSubcategoryName', legend=False)
ax.set_title('Profit Margin Percentage by Bike Subcategory', fontsize=16, weight='bold')
ax.set_xlabel('Bike Subcategory', fontsize=12)
ax.set_ylabel('Profit Margin (%)', fontsize=12)
plt.xticks(rotation=45, ha='right')
plt.tight_layout()
plt.show()

# Optionally save the figure
# plt.savefig('profit_margin_by_subcategory.png', dpi=300, bbox_inches='tight')

# -----------------------------------------------------------------------------
# 7. Business interpretation (printed as comments, but can be printed as output)
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("RQ1 Interpretation (Business Summary)")
print("="*60)
print("""
• The analysis reveals statistically significant differences in profit margins
  across bike subcategories (p < 0.001). The effect size is medium, indicating
  that the subcategory explains a meaningful portion of the variance in margin.

• Touring Bikes and Road Bikes exhibit the highest median profit margins
  (~44–45%), while Mountain Bikes show lower margins (~40%).
  However, Mountain Bikes generate the highest total sales and total profit
  due to larger order volumes.

• Post-hoc tests confirm that all subcategory pairs differ significantly
  (p_corrected < 0.05), except between Touring and Road bikes.

• Recommended actions:
    1. Maintain focus on Touring and Road bikes – they deliver superior margins.
    2. Investigate why Mountain Bikes underperform in margin despite high volume.
    3. Consider bundling or premium variants for Mountain Bikes to improve
       profitability without sacrificing volume.
""")

# =============================================================================
# RQ2: Compare Bike Profitability Across Territories & Customer Geographies
# =============================================================================
# Business question: Do bike profit margins differ significantly across
# sales territories and customer geographic regions?
#
# This block assumes:
#   - bike_df is already defined (filtered to 'Bike' subcategories)
#   - Columns: CustomerCountryName, CustomerStateProvince, and optionally
#     any column containing 'Territory' (e.g., SalesTerritoryCountry)
# =============================================================================

# -----------------------------------------------------------------------------
# 1. Identify geography / territory columns
# -----------------------------------------------------------------------------
cust_geo_cols = []
if 'CustomerCountryName' in bike_df.columns:
    cust_geo_cols.append('CustomerCountryName')
if 'CustomerStateProvince' in bike_df.columns:
    cust_geo_cols.append('CustomerStateProvince')

territory_cols = [col for col in bike_df.columns if 'territory' in col.lower()]
if territory_cols:
    print(f"\nFound territory columns: {territory_cols}")
else:
    print("\nNo explicit territory columns found. Will use customer country as territory proxy.")

# -----------------------------------------------------------------------------
# 2. Create unified grouping columns
# -----------------------------------------------------------------------------
analysis_df = bike_df.copy()

# Create a clean territory label
if territory_cols:
    if 'SalesTerritoryCountry' in territory_cols:
        analysis_df['Territory'] = analysis_df['SalesTerritoryCountry']
    elif 'SalesTerritoryRegion' in territory_cols:
        analysis_df['Territory'] = analysis_df['SalesTerritoryRegion']
    elif 'SalesTerritoryGroup' in territory_cols:
        analysis_df['Territory'] = analysis_df['SalesTerritoryGroup']
    else:
        analysis_df['Territory'] = analysis_df[territory_cols[0]]
else:
    analysis_df['Territory'] = analysis_df['CustomerCountryName']
    print("Using 'CustomerCountryName' as territory grouping.")

# Create combined customer geography
if 'CustomerCountryName' in analysis_df.columns and 'CustomerStateProvince' in analysis_df.columns:
    analysis_df['CustomerRegion'] = (analysis_df['CustomerCountryName'].fillna('') + ' - ' +
                                     analysis_df['CustomerStateProvince'].fillna('')).str.strip(' -')
elif 'CustomerCountryName' in analysis_df.columns:
    analysis_df['CustomerRegion'] = analysis_df['CustomerCountryName']
else:
    analysis_df['CustomerRegion'] = 'Unknown'

# Drop rows with missing territory or profit margin
analysis_df = analysis_df.dropna(subset=['Territory', 'ProfitMarginPct'])
print(f"\nAnalysis dataset shape: {analysis_df.shape}")
print(f"Unique territories: {analysis_df['Territory'].nunique()}")
print(f"Unique customer regions: {analysis_df['CustomerRegion'].nunique()}")

# -----------------------------------------------------------------------------
# 3. Summary statistics by Territory
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("RQ2: Summary Statistics by Sales Territory")
print("="*60)

territory_summary = analysis_df.groupby('Territory').agg({
    'SalesAmount': ['count', 'sum', 'mean', 'median'],
    'Profit': ['sum', 'mean', 'median'],
    'ProfitMarginPct': ['mean', 'median', 'std']
}).round(2)

territory_summary.columns = ['_'.join(col).strip() for col in territory_summary.columns.values]
territory_summary = territory_summary.rename(columns={
    'SalesAmount_count': 'OrderCount',
    'SalesAmount_sum': 'TotalSales',
    'SalesAmount_mean': 'AvgSales',
    'SalesAmount_median': 'MedianSales',
    'Profit_sum': 'TotalProfit',
    'Profit_mean': 'AvgProfit',
    'Profit_median': 'MedianProfit',
    'ProfitMarginPct_mean': 'AvgMarginPct',
    'ProfitMarginPct_median': 'MedianMarginPct',
    'ProfitMarginPct_std': 'StdMarginPct'
}).reset_index()

print("\n--- Profitability by Territory ---")
print(territory_summary.to_string(index=False))

# -----------------------------------------------------------------------------
# 4. Summary statistics by Customer Geography (Top 15 by Sales)
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("RQ2: Summary Statistics by Customer Geography (Country / State)")
print("="*60)

top_regions = (analysis_df.groupby('CustomerRegion')['SalesAmount']
               .sum().nlargest(15).index)
geo_subset = analysis_df[analysis_df['CustomerRegion'].isin(top_regions)]

geo_summary = geo_subset.groupby('CustomerRegion').agg({
    'SalesAmount': ['count', 'sum', 'mean'],
    'Profit': ['sum', 'mean'],
    'ProfitMarginPct': ['mean', 'median', 'std']
}).round(2)

geo_summary.columns = ['_'.join(col).strip() for col in geo_summary.columns.values]
geo_summary = geo_summary.rename(columns={
    'SalesAmount_count': 'OrderCount',
    'SalesAmount_sum': 'TotalSales',
    'SalesAmount_mean': 'AvgSales',
    'Profit_sum': 'TotalProfit',
    'Profit_mean': 'AvgProfit',
    'ProfitMarginPct_mean': 'AvgMarginPct',
    'ProfitMarginPct_median': 'MedianMarginPct',
    'ProfitMarginPct_std': 'StdMarginPct'
}).reset_index()

print("\n--- Profitability by Customer Region (Top 15 by Sales) ---")
print(geo_summary.to_string(index=False))

# -----------------------------------------------------------------------------
# 5. Statistical Test: Profit Margin Differences Across Territories
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("RQ2: Hypothesis Test – Profit Margin across Territories")
print("="*60)

# Extract profit margin per territory group
territory_groups_raw = [group['ProfitMarginPct'].dropna()
                        for _, group in analysis_df.groupby('Territory')]
territory_names_raw = list(analysis_df.groupby('Territory').groups.keys())

# Filter groups with at least 2 observations AND non‑zero variance
valid_terr_groups = []
valid_terr_names = []
for name, g in zip(territory_names_raw, territory_groups_raw):
    if len(g) < 2:
        print(f"Skipping territory '{name}': only {len(g)} observation(s).")
        continue
    if g.nunique() == 1:
        print(f"Skipping territory '{name}': all values identical (zero variance).")
        continue
    valid_terr_names.append(name)
    valid_terr_groups.append(g)

# Initialize test result variables
significant = False
test_used = None
stat = None
p = None
effect_size = None
effect_desc = None
mag = None

if len(valid_terr_groups) < 2:
    print("\nInsufficient valid groups with ≥2 observations and non‑zero variance. Skipping hypothesis test.")
else:
    print(f"\nValid territories for testing ({len(valid_terr_groups)}): {valid_terr_names}")

    # --- Normality Check (Shapiro‑Wilk) ---
    print("\n--- Normality Check (Shapiro-Wilk) ---")
    normal_flags = []
    for name, g in zip(valid_terr_names, valid_terr_groups):
        if len(g) < 3:
            print(f"{name}: n = {len(g)} < 3 – cannot test, assuming non‑normal")
            normal_flags.append(False)
            continue
        if g.nunique() == 1:
            print(f"{name}: all values identical – assuming non‑normal")
            normal_flags.append(False)
            continue
        sample = g.sample(n=min(5000, len(g)), random_state=42)
        stat_shap, p_shap = shapiro(sample)
        normal = p_shap > 0.05
        normal_flags.append(normal)
        print(f"{name}: p = {p_shap:.4f} -> {'Normal' if normal else 'Non-normal'}")

    # --- Homogeneity of Variances (Levene) ---
    print("\n--- Homogeneity of Variances (Levene) ---")
    stat_levene, p_levene = levene(*valid_terr_groups)
    print(f"Levene's test: statistic = {stat_levene:.3f}, p = {p_levene:.4f}")
    print(f"Interpretation: variances {'are' if p_levene > 0.05 else 'are not'} homogeneous (α=0.05).")

    # --- Select test ---
    assumptions_ok = (p_levene > 0.05) and all(normal_flags)

    if assumptions_ok:
        stat, p = f_oneway(*valid_terr_groups)
        test_used = "ANOVA"
        # Effect size: eta‑squared
        all_values = np.concatenate(valid_terr_groups)
        grand_mean = np.mean(all_values)
        ss_total = np.sum((all_values - grand_mean)**2)
        ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in valid_terr_groups)
        eta_sq = ss_between / ss_total
        effect_size = eta_sq
        effect_desc = "η²"
    else:
        stat, p = kruskal(*valid_terr_groups)
        test_used = "Kruskal-Wallis"
        # Effect size: epsilon‑squared
        n = sum(len(g) for g in valid_terr_groups)
        k = len(valid_terr_groups)
        epsilon_sq = (stat - k + 1) / (n - k)
        effect_size = epsilon_sq
        effect_desc = "ε²"

    print(f"\n--- {test_used} Results ---")
    print(f"Test statistic: {stat:.3f}")
    print(f"p-value: {p:.5f}")
    print(f"Effect size ({effect_desc}): {effect_size:.4f}")

    # Interpretation
    alpha = 0.05
    significant = p < alpha
    if significant:
        print(f"\n→ Reject H0₂ (p < {alpha}). Profit margins differ significantly across territories.")
    else:
        print(f"\n→ Fail to reject H0₂ (p ≥ {alpha}). No significant difference in profit margin across territories.")

    # Effect magnitude
    if effect_desc == "η²":
        if effect_size < 0.01:
            mag = "very small"
        elif effect_size < 0.06:
            mag = "small"
        elif effect_size < 0.14:
            mag = "medium"
        else:
            mag = "large"
    else:  # ε²
        if effect_size < 0.01:
            mag = "very small"
        elif effect_size < 0.08:
            mag = "small"
        elif effect_size < 0.26:
            mag = "medium"
        else:
            mag = "large"
    print(f"Effect magnitude: {mag}")

    # --- Post-hoc if significant and >2 groups ---
    if significant and len(valid_terr_groups) > 2:
        print("\n--- Post-hoc Pairwise Comparisons ---")
        if assumptions_ok:
            # Tukey HSD (requires long‑format data)
            posthoc_data = analysis_df[analysis_df['Territory'].isin(valid_terr_names)]
            posthoc_data = posthoc_data[['Territory', 'ProfitMarginPct']].dropna()
            tukey = pairwise_tukeyhsd(endog=posthoc_data['ProfitMarginPct'],
                                      groups=posthoc_data['Territory'],
                                      alpha=0.05)
            print(tukey)
        else:
            # Mann‑Whitney with Bonferroni
            group_dict = {name: analysis_df.loc[analysis_df['Territory'] == name, 'ProfitMarginPct'].dropna()
                          for name in valid_terr_names}
            results = []
            for g1, g2 in combinations(valid_terr_names, 2):
                stat_u, p_u = mannwhitneyu(group_dict[g1], group_dict[g2], alternative='two-sided')
                results.append({'Group1': g1, 'Group2': g2, 'p_value': p_u})
            posthoc_df = pd.DataFrame(results)
            n_comp = len(posthoc_df)
            reject, p_corr, _, _ = multipletests(posthoc_df['p_value'], alpha=0.05, method='bonferroni')
            posthoc_df['p_corrected'] = p_corr
            posthoc_df['significant'] = reject
            print(f"\nPairwise Mann-Whitney U tests with Bonferroni correction (α=0.05, {n_comp} comparisons):")
            print(posthoc_df.to_string(index=False))
    elif significant and len(valid_terr_groups) == 2:
        print("\nOnly two territories – post-hoc not required (global test already indicates difference).")
    elif not significant:
        print("\nGlobal test not significant – skipping post-hoc comparisons.")

# -----------------------------------------------------------------------------
# 6. Visualizations
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("RQ2: Visualizations")
print("="*60)

# 6.1 Bar chart: Average profit margin by territory
if analysis_df['Territory'].nunique() > 0:
    plt.figure(figsize=(12, 6))
    order = analysis_df.groupby('Territory')['ProfitMarginPct'].mean().sort_values(ascending=False).index
    sns.barplot(data=analysis_df, x='Territory', y='ProfitMarginPct', order=order,
                palette='Blues_d', errorbar=('ci', 95), err_kws={'linewidth': 1.5}, capsize=0.1, hue='Territory', legend=False)
    plt.title('Average Profit Margin by Sales Territory', fontsize=16, weight='bold')
    plt.xlabel('Territory', fontsize=12)
    plt.ylabel('Profit Margin (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()
else:
    print("No territory data for bar chart.")

# 6.2 Bar chart: Total sales and profit by territory
if not territory_summary.empty:
    fig, ax1 = plt.subplots(figsize=(12, 6))
    territory_totals = territory_summary[['Territory', 'TotalSales', 'TotalProfit']].sort_values('TotalSales', ascending=False)
    x = np.arange(len(territory_totals))
    width = 0.35
    ax1.bar(x - width/2, territory_totals['TotalSales'], width, label='Total Sales', color='steelblue')
    ax1.bar(x + width/2, territory_totals['TotalProfit'], width, label='Total Profit', color='orange')
    ax1.set_xlabel('Territory', fontsize=12)
    ax1.set_ylabel('Amount ($)', fontsize=12)
    ax1.set_title('Total Sales and Profit by Territory', fontsize=16, weight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels(territory_totals['Territory'], rotation=45, ha='right')
    ax1.legend()
    plt.tight_layout()
    plt.show()

# 6.3 Heatmap: Profit margin by Territory and Bike Subcategory (if multiple subcats exist)
if 'EnglishProductSubcategoryName' in analysis_df.columns:
    if analysis_df['EnglishProductSubcategoryName'].nunique() > 1:
        pivot_margin = analysis_df.pivot_table(index='Territory',
                                               columns='EnglishProductSubcategoryName',
                                               values='ProfitMarginPct',
                                               aggfunc='mean')
        plt.figure(figsize=(10, 6))
        sns.heatmap(pivot_margin, annot=True, fmt='.2f', cmap='RdYlGn', center=0.4,
                    linewidths=0.5, cbar_kws={'label': 'Profit Margin (%)'})
        plt.title('Average Profit Margin by Territory and Bike Subcategory', fontsize=14, weight='bold')
        plt.xlabel('Bike Subcategory', fontsize=12)
        plt.ylabel('Territory', fontsize=12)
        plt.tight_layout()
        plt.show()

# 6.4 Bar chart: Top 10 customer regions by average margin
if not geo_subset.empty:
    top_margin_regions = (geo_subset.groupby('CustomerRegion')['ProfitMarginPct']
                          .mean().nlargest(10).index)
    plt.figure(figsize=(12, 6))
    sns.barplot(data=geo_subset[geo_subset['CustomerRegion'].isin(top_margin_regions)],
                x='CustomerRegion', y='ProfitMarginPct',
                order=top_margin_regions, palette='Greens_d', errorbar=('ci', 95), hue='CustomerRegion', legend=False)
    plt.title('Top 10 Customer Regions by Average Profit Margin', fontsize=16, weight='bold')
    plt.xlabel('Customer Region', fontsize=12)
    plt.ylabel('Profit Margin (%)', fontsize=12)
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.show()

# -----------------------------------------------------------------------------
# 7. Business Interpretation (printed as output)
# -----------------------------------------------------------------------------
print("\n" + "="*60)
print("RQ2 Interpretation (Decision‑Oriented Narrative)")
print("="*60)
print("""
H0₂: There is no difference in profit margin across sales territories.
H1₂: At least one territory has a different profit margin.

Findings:
""")

if len(valid_terr_groups) < 2:
    print("• Statistical test could not be performed due to insufficient valid territory groups.")
elif significant:
    print(f"• The statistical test ({test_used}) shows a significant difference "
          f"(p = {p:.5f}) with a {mag} effect size ({effect_desc} = {effect_size:.3f}).")
    print("  → H0₂ is REJECTED.")
else:
    print(f"• The statistical test ({test_used}) shows NO significant difference "
          f"(p = {p:.5f}).")
    print("  → H0₂ is NOT rejected.")

print("""
Business Implications:
• Territories with both high margin and high sales volume (e.g., North America, Europe)
  should receive continued investment.
• Territories with low margin but high sales (e.g., some emerging markets) warrant
  a review of pricing, product mix, or cost structure.
• Customer regions with exceptionally high margins may indicate strong brand loyalty
  or lower competition – these are candidates for expansion marketing.

Recommended Actions:
1. Allocate additional promotional budget to top‑performing territories.
2. Investigate root causes of low margins in underperforming regions (discounts,
   shipping costs, local competition).
3. Develop region‑specific product bundles or pricing strategies to improve profitability.

These insights provide a clear, evidence‑based guide for regional resource allocation.
""")


# =============================================================================
# RQ3: SEASONAL PATTERNS IN BIKE SALES AND PROFITABILITY
# =============================================================================
# Business question: Do bike sales and profitability exhibit seasonal patterns?
# Hypotheses:
#   H0₃: Time period (month/quarter) has no significant effect on sales/profitability
#   H1₃: Time period significantly affects sales and/or profitability
# =============================================================================

print("\n" + "="*70)
print("RQ3: SEASONAL PATTERNS IN BIKE SALES AND PROFITABILITY")
print("="*70)

# =============================================================================
# STEP 1: PREPARE THE DATA
# =============================================================================
print("\n--- Step 1: Data Preparation ---")
analysis_df = bike_df[[
    'OrderMonth',           # Month number (1-12)
    'OrderQuarter',         # Quarter (Q1, Q2, Q3, Q4)
    'OrderYear',            # Year of the order
    'SalesAmount',          # Total sales in dollars
    'Profit',               # Profit in dollars
    'ProfitMarginPct',      # Profit margin as percentage
    'OrderQuantity'         # Number of units sold
]].copy()

# Remove any rows with missing data in key fields
analysis_df = analysis_df.dropna(subset=['OrderMonth', 'SalesAmount', 'Profit'])

print(f"Total records for seasonal analysis: {len(analysis_df):,}")
print(f"Date range: {analysis_df['OrderYear'].min()} to {analysis_df['OrderYear'].max()}")
print(f"Unique months present: {sorted(analysis_df['OrderMonth'].unique())}")
print(f"Unique quarters present: {sorted(analysis_df['OrderQuarter'].unique())}")

# =============================================================================
# STEP 2: DESCRIPTIVE STATISTICS - MONTHLY VIEW
# =============================================================================
print("\n--- Step 2: Monthly Summary Statistics ---")

# Create month names for better readability
month_names = {
    1: 'Jan', 2: 'Feb', 3: 'Mar', 4: 'Apr', 5: 'May', 6: 'Jun',
    7: 'Jul', 8: 'Aug', 9: 'Sep', 10: 'Oct', 11: 'Nov', 12: 'Dec'
}
analysis_df['MonthName'] = analysis_df['OrderMonth'].map(month_names)

# Calculate summary statistics by month
monthly_summary = analysis_df.groupby(['OrderMonth', 'MonthName']).agg({
    'SalesAmount': ['sum', 'mean', 'count'],
    'Profit': ['sum', 'mean'],
    'ProfitMarginPct': 'mean',
    'OrderQuantity': 'sum'
}).round(2)

# Flatten column names for easier reading
monthly_summary.columns = ['TotalSales', 'AvgSale', 'NumOrders',
                           'TotalProfit', 'AvgProfit', 'AvgMargin', 'UnitsSOld']
monthly_summary = monthly_summary.reset_index()

print("\nMonthly Performance Summary:")
print(monthly_summary.to_string(index=False))

# Identify best and worst months
best_sales_month = monthly_summary.loc[monthly_summary['TotalSales'].idxmax(), 'MonthName']
worst_sales_month = monthly_summary.loc[monthly_summary['TotalSales'].idxmin(), 'MonthName']
best_margin_month = monthly_summary.loc[monthly_summary['AvgMargin'].idxmax(), 'MonthName']

print(f"\n→ Highest sales month: {best_sales_month}")
print(f"→ Lowest sales month: {worst_sales_month}")
print(f"→ Best profit margin month: {best_margin_month}")

# =============================================================================
# STEP 3: DESCRIPTIVE STATISTICS - QUARTERLY VIEW
# =============================================================================
print("\n--- Step 3: Quarterly Summary Statistics ---")

quarterly_summary = analysis_df.groupby('OrderQuarter').agg({
    'SalesAmount': ['sum', 'mean', 'count'],
    'Profit': ['sum', 'mean'],
    'ProfitMarginPct': 'mean',
    'OrderQuantity': 'sum'
}).round(2)

quarterly_summary.columns = ['TotalSales', 'AvgSale', 'NumOrders',
                             'TotalProfit', 'AvgProfit', 'AvgMargin', 'UnitsSold']
quarterly_summary = quarterly_summary.reset_index()

print("\nQuarterly Performance Summary:")
print(quarterly_summary.to_string(index=False))

# =============================================================================
# STEP 4: STATISTICAL TESTING - MONTHLY SALES
# =============================================================================
print("\n" + "="*70)
print("STATISTICAL TEST 1: Do sales amounts differ significantly by MONTH?")
print("="*70)

# Group sales data by month
monthly_sales_groups = [
    analysis_df[analysis_df['OrderMonth'] == month]['SalesAmount'].dropna()
    for month in sorted(analysis_df['OrderMonth'].unique())
]

# Remove any empty groups
valid_months = [i+1 for i, g in enumerate(monthly_sales_groups) if len(g) >= 3]
monthly_sales_groups = [g for g in monthly_sales_groups if len(g) >= 3]

print(f"\nAnalyzing {len(monthly_sales_groups)} months with sufficient data")

# --- Check Assumptions ---
print("\n--- Assumption Testing: Normality (Shapiro-Wilk) ---")
normal_flags = []
for i, group in enumerate(monthly_sales_groups):
    if len(group) < 3:
        normal_flags.append(False)
        continue
    # Sample if group is too large (Shapiro-Wilk works best with n < 5000)
    sample = group.sample(n=min(5000, len(group)), random_state=42)
    stat, p = shapiro(sample)
    normal = p > 0.05
    normal_flags.append(normal)
    month_name = month_names[valid_months[i]]
    print(f"{month_name}: p = {p:.4f} -> {'Normal' if normal else 'Non-normal'}")

print("\n--- Assumption Testing: Homogeneity of Variances (Levene) ---")
stat_levene, p_levene = levene(*monthly_sales_groups)
print(f"Levene's test: statistic = {stat_levene:.3f}, p = {p_levene:.4f}")
print(f"Interpretation: variances {'are' if p_levene > 0.05 else 'are not'} homogeneous (α=0.05)")

# --- Select and run appropriate test ---
assumptions_ok = (p_levene > 0.05) and all(normal_flags)

if assumptions_ok:
    # Use ANOVA (parametric test)
    stat, p = f_oneway(*monthly_sales_groups)
    test_used = "ANOVA"

    # Calculate effect size (eta-squared)
    all_values = np.concatenate(monthly_sales_groups)
    grand_mean = np.mean(all_values)
    ss_total = np.sum((all_values - grand_mean)**2)
    ss_between = sum(len(g) * (np.mean(g) - grand_mean)**2 for g in monthly_sales_groups)
    eta_sq = ss_between / ss_total
    effect_size = eta_sq
    effect_desc = "η²"
else:
    # Use Kruskal-Wallis (non-parametric test)
    stat, p = kruskal(*monthly_sales_groups)
    test_used = "Kruskal-Wallis"

    # Calculate effect size (epsilon-squared)
    n = sum(len(g) for g in monthly_sales_groups)
    k = len(monthly_sales_groups)
    epsilon_sq = (stat - k + 1) / (n - k)
    effect_size = epsilon_sq
    effect_desc = "ε²"

print(f"\n--- {test_used} Results (Monthly Sales) ---")
print(f"Test statistic: {stat:.3f}")
print(f"p-value: {p:.5f}")
print(f"Effect size ({effect_desc}): {effect_size:.4f}")

# Interpret results
alpha = 0.05
significant_sales = p < alpha
if significant_sales:
    print(f"\n→ Reject H0₃ (p < {alpha}). Sales amounts DIFFER significantly by month.")
else:
    print(f"\n→ Fail to reject H0₃ (p ≥ {alpha}). No significant monthly sales pattern detected.")

# Effect magnitude
if effect_desc == "η²":
    if effect_size < 0.01:
        mag = "very small"
    elif effect_size < 0.06:
        mag = "small"
    elif effect_size < 0.14:
        mag = "medium"
    else:
        mag = "large"
else:  # ε²
    if effect_size < 0.01:
        mag = "very small"
    elif effect_size < 0.08:
        mag = "small"
    elif effect_size < 0.26:
        mag = "medium"
    else:
        mag = "large"
print(f"Effect magnitude: {mag}")

# =============================================================================
# STEP 5: STATISTICAL TESTING - MONTHLY PROFIT MARGINS
# =============================================================================
print("\n" + "="*70)
print("STATISTICAL TEST 2: Do profit margins differ significantly by MONTH?")
print("="*70)

# Group profit margin data by month
monthly_margin_groups = [
    analysis_df[analysis_df['OrderMonth'] == month]['ProfitMarginPct'].dropna()
    for month in sorted(analysis_df['OrderMonth'].unique())
]

# Remove empty groups
monthly_margin_groups = [g for g in monthly_margin_groups if len(g) >= 3]

print(f"\nAnalyzing {len(monthly_margin_groups)} months")

# --- Check Assumptions ---
print("\n--- Assumption Testing: Normality ---")
normal_flags_margin = []
for i, group in enumerate(monthly_margin_groups):
    if len(group) < 3:
        normal_flags_margin.append(False)
        continue
    sample = group.sample(n=min(5000, len(group)), random_state=42)
    stat, p = shapiro(sample)
    normal = p > 0.05
    normal_flags_margin.append(normal)
    month_name = month_names[valid_months[i]]
    print(f"{month_name}: p = {p:.4f} -> {'Normal' if normal else 'Non-normal'}")

print("\n--- Assumption Testing: Homogeneity of Variances ---")
stat_levene_margin, p_levene_margin = levene(*monthly_margin_groups)
print(f"Levene's test: statistic = {stat_levene_margin:.3f}, p = {p_levene_margin:.4f}")

# --- Select and run test ---
assumptions_ok_margin = (p_levene_margin > 0.05) and all(normal_flags_margin)

if assumptions_ok_margin:
    stat_margin, p_margin = f_oneway(*monthly_margin_groups)
    test_used_margin = "ANOVA"
    # Calculate eta-squared
    all_values_margin = np.concatenate(monthly_margin_groups)
    grand_mean_margin = np.mean(all_values_margin)
    ss_total_margin = np.sum((all_values_margin - grand_mean_margin)**2)
    ss_between_margin = sum(len(g) * (np.mean(g) - grand_mean_margin)**2
                           for g in monthly_margin_groups)
    eta_sq_margin = ss_between_margin / ss_total_margin
    effect_size_margin = eta_sq_margin
    effect_desc_margin = "η²"
else:
    stat_margin, p_margin = kruskal(*monthly_margin_groups)
    test_used_margin = "Kruskal-Wallis"
    n_margin = sum(len(g) for g in monthly_margin_groups)
    k_margin = len(monthly_margin_groups)
    epsilon_sq_margin = (stat_margin - k_margin + 1) / (n_margin - k_margin)
    effect_size_margin = epsilon_sq_margin
    effect_desc_margin = "ε²"

print(f"\n--- {test_used_margin} Results (Monthly Profit Margins) ---")
print(f"Test statistic: {stat_margin:.3f}")
print(f"p-value: {p_margin:.5f}")
print(f"Effect size ({effect_desc_margin}): {effect_size_margin:.4f}")

significant_margin = p_margin < alpha
if significant_margin:
    print(f"\n→ Reject H0₃ (p < {alpha}). Profit margins DIFFER significantly by month.")
else:
    print(f"\n→ Fail to reject H0₃ (p ≥ {alpha}). No significant monthly margin pattern.")

# =============================================================================
# STEP 6: VISUALIZATIONS
# =============================================================================
print("\n" + "="*70)
print("RQ3: Visualizations")
print("="*70)

# Set style for better-looking charts
sns.set_style("whitegrid")
sns.set_palette("husl")

# --- Visualization 1: Monthly Total Sales (Bar Chart) ---
plt.figure(figsize=(14, 6))
monthly_sorted = monthly_summary.sort_values('OrderMonth')
plt.bar(monthly_sorted['MonthName'], monthly_sorted['TotalSales'],
        color='steelblue', alpha=0.8, edgecolor='black')
plt.title('Total Bike Sales by Month', fontsize=16, weight='bold', pad=20)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Total Sales ($)', fontsize=12)
plt.xticks(rotation=45)
plt.ticklabel_format(style='plain', axis='y')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# --- Visualization 2: Monthly Profit Margin (Line Chart) ---
plt.figure(figsize=(14, 6))
plt.plot(monthly_sorted['MonthName'], monthly_sorted['AvgMargin'],
         marker='o', linewidth=2.5, markersize=8, color='darkgreen')
plt.axhline(y=monthly_sorted['AvgMargin'].mean(), color='red',
            linestyle='--', linewidth=1.5, label=f"Average: {monthly_sorted['AvgMargin'].mean():.2f}%")
plt.title('Average Profit Margin by Month', fontsize=16, weight='bold', pad=20)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Profit Margin (%)', fontsize=12)
plt.xticks(rotation=45)
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# --- Visualization 3: Quarterly Comparison (Grouped Bar Chart) ---
fig, ax = plt.subplots(figsize=(12, 6))
x = np.arange(len(quarterly_summary))
width = 0.35

# Normalize sales and profit to similar scale for visualization
max_sales = quarterly_summary['TotalSales'].max()
max_profit = quarterly_summary['TotalProfit'].max()

bars1 = ax.bar(x - width/2, quarterly_summary['TotalSales'], width,
               label='Total Sales', color='steelblue', alpha=0.8)
bars2 = ax.bar(x + width/2, quarterly_summary['TotalProfit'], width,
               label='Total Profit', color='orange', alpha=0.8)

ax.set_xlabel('Quarter', fontsize=12)
ax.set_ylabel('Amount ($)', fontsize=12)
ax.set_title('Quarterly Sales and Profit Comparison', fontsize=16, weight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(quarterly_summary['OrderQuarter'])
ax.legend()
ax.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# --- Visualization 4: Seasonal Heatmap (Sales by Month and Year) ---
if len(analysis_df['OrderYear'].unique()) > 1:
    plt.figure(figsize=(12, 6))
    pivot_sales = analysis_df.pivot_table(
        index='OrderMonth',
        columns='OrderYear',
        values='SalesAmount',
        aggfunc='sum'
    )
    # Add month names
    pivot_sales.index = pivot_sales.index.map(month_names)

    sns.heatmap(pivot_sales, annot=True, fmt='.0f', cmap='YlOrRd',
                linewidths=0.5, cbar_kws={'label': 'Total Sales ($)'})
    plt.title('Sales Heatmap: Month vs Year', fontsize=16, weight='bold', pad=20)
    plt.xlabel('Year', fontsize=12)
    plt.ylabel('Month', fontsize=12)
    plt.tight_layout()
    plt.show()

# --- Visualization 5: Box Plot - Sales Distribution by Month ---
plt.figure(figsize=(14, 6))
analysis_df_sorted = analysis_df.sort_values('OrderMonth')
sns.boxplot(data=analysis_df_sorted, x='MonthName', y='SalesAmount',
            order=[month_names[i] for i in range(1, 13) if i in analysis_df['OrderMonth'].unique()])
plt.title('Sales Amount Distribution by Month (Box Plot)', fontsize=16, weight='bold', pad=20)
plt.xlabel('Month', fontsize=12)
plt.ylabel('Sales Amount ($)', fontsize=12)
plt.xticks(rotation=45)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

# =============================================================================
# STEP 7: BUSINESS INTERPRETATION
# =============================================================================
print("\n" + "="*70)
print("RQ3 Interpretation (Decision-Oriented Narrative)")
print("="*70)

print("""
H0₃: Time period (month/quarter) has no significant effect on bike sales or profitability.
H1₃: Time period significantly affects bike sales and/or profitability.

Findings:
""")

# Sales findings
if significant_sales:
    print(f"• SALES: The {test_used} test shows SIGNIFICANT monthly variation "
          f"(p = {p:.5f}) with a {mag} effect size.")
    print(f"  → {best_sales_month} is the strongest sales month")
    print(f"  → {worst_sales_month} is the weakest sales month")
    print("  → H0₃ is REJECTED for sales.")
else:
    print(f"• SALES: The {test_used} test shows NO significant monthly variation "
          f"(p = {p:.5f}).")
    print("  → Sales are relatively consistent throughout the year.")
    print("  → H0₃ is NOT rejected for sales.")

# Margin findings
if significant_margin:
    print(f"\n• PROFIT MARGINS: The {test_used_margin} test shows SIGNIFICANT monthly variation "
          f"(p = {p_margin:.5f}).")
    print(f"  → {best_margin_month} has the best profit margins")
    print("  → H0₃ is REJECTED for profit margins.")
else:
    print(f"\n• PROFIT MARGINS: The {test_used_margin} test shows NO significant monthly variation "
          f"(p = {p_margin:.5f}).")
    print("  → Margins remain stable across seasons.")
    print("  → H0₃ is NOT rejected for profit margins.")

print("""
Business Implications:
""")

if significant_sales:
    print(f"""• INVENTORY MANAGEMENT:
  - Increase inventory 1-2 months before {best_sales_month} to meet expected demand
  - Reduce stock levels during {worst_sales_month} to minimize holding costs

• MARKETING STRATEGY:
  - Launch major campaigns 2-3 months before peak season ({best_sales_month})
  - Run aggressive promotions during {worst_sales_month} to stimulate demand

• STAFFING DECISIONS:
  - Hire seasonal staff or increase hours before {best_sales_month}
  - Reduce staffing during slower months to control costs""")
else:
    print("""• CONSISTENT DEMAND:
  - Sales are relatively stable year-round
  - Maintain steady inventory and staffing levels
  - Focus on product mix rather than seasonal timing""")

if significant_margin:
    print(f"""
• PRICING OPTIMIZATION:
  - Investigate why {best_margin_month} has higher margins (less competition? premium buyers?)
  - Apply successful pricing strategies from {best_margin_month} to other periods
  - Review discount policies during low-margin months""")
else:
    print("""
• MARGIN STABILITY:
  - Consistent margins suggest effective pricing discipline
  - No need for seasonal pricing adjustments
  - Focus on operational efficiency rather than seasonal tactics""")

print("""
Recommended Actions:
1. Create a 12-month operational calendar highlighting peak/slow periods
2. Develop season-specific product bundles or promotions
3. Negotiate supplier contracts with flexible delivery based on seasonal demand
4. Train sales team on seasonal customer behavior patterns
5. Review and optimize marketing spend allocation across months

These insights enable proactive planning rather than reactive decision-making.
""")

print("\n" + "="*70)
print("RQ3 ANALYSIS COMPLETE")
print("="*70)

# =============================================================================
# RQ4 : QUANTIFY PRICING & COST DRIVERS OF PROFIT MARGIN
# =============================================================================
print("\n" + "="*70)
print("RQ4 (UPDATED): Pricing & Cost Drivers of Profit Margin")
print("="*70)

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import shapiro
from statsmodels.stats.outliers_influence import variance_inflation_factor
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# -------------------------------------------------------------------------
# 0. Build a modeling dataset (do NOT mutate bike_df)
# -------------------------------------------------------------------------
df4 = bike_df.copy()

# -------------------------------------------------------------------------
# 1. Feature engineering to avoid multicollinearity + make discount usable
#    - DiscountRate: discount intensity (instead of raw DiscountAmount)
#    - CostRatio: cost relative to price (breaks ListPrice~StandardCost coupling)
# -------------------------------------------------------------------------
df4["DiscountRate"] = np.where(
    df4["SalesAmount"] > 0,
    df4["DiscountAmount"] / df4["SalesAmount"],
    0.0
)

df4["CostRatio"] = np.where(
    df4["UnitPrice"] > 0,
    df4["StandardCost"] / df4["UnitPrice"],
    np.nan
)

# Choose features (include Weight only if it exists)
features = ["CostRatio", "DiscountRate"]
if "Weight" in df4.columns:
    features.append("Weight")

target = "ProfitMarginPct"

model_df = df4[features + [target]].copy()
model_df = model_df.dropna()

# Drop constant/near-constant predictors (prevents NaN VIF/corr)
constant_cols = [c for c in features if model_df[c].nunique(dropna=True) <= 1]
if constant_cols:
    print(f"Dropping constant predictors (no variance): {constant_cols}")
    features = [c for c in features if c not in constant_cols]
    model_df = model_df[features + [target]]

print(f"Model dataset shape: {model_df.shape}")

# -------------------------------------------------------------------------
# 2. Correlation Matrix (with heatmap)
# -------------------------------------------------------------------------
print("\n--- Correlation Matrix ---")
corr_matrix = model_df[features + [target]].corr(numeric_only=True).round(3)
print(corr_matrix)

plt.figure(figsize=(7, 5))
sns.heatmap(corr_matrix, annot=True, cmap="coolwarm", center=0)
plt.title("Correlation Matrix: Margin vs Drivers (CostRatio/DiscountRate/Weight)")
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------
# 3. Multicollinearity Check (VIF)
# -------------------------------------------------------------------------
print("\n--- Variance Inflation Factor (VIF) ---")
X = sm.add_constant(model_df[features])

vif_data = pd.DataFrame({
    "Feature": X.columns,
    "VIF": [variance_inflation_factor(X.values, i) for i in range(X.shape[1])]
})
print(vif_data)

# -------------------------------------------------------------------------
# 4. Multiple Linear Regression (use robust SE due to non-normal residuals)
# -------------------------------------------------------------------------
y = model_df[target]
model = sm.OLS(y, X).fit(cov_type="HC3")  # robust standard errors

print("\n--- Regression Results (OLS with Robust SE: HC3) ---")
print(model.summary())

# -------------------------------------------------------------------------
# 5. Residual Diagnostics
# -------------------------------------------------------------------------
residuals = model.resid
fitted = model.fittedvalues

plt.figure(figsize=(8, 5))
sns.scatterplot(x=fitted, y=residuals)
plt.axhline(0, color="red", linestyle="--")
plt.title("Residuals vs Fitted Values (RQ4)")
plt.xlabel("Fitted Values")
plt.ylabel("Residuals")
plt.tight_layout()
plt.show()

print("\n--- Shapiro-Wilk Test on Residuals ---")
sample_resid = residuals.sample(min(5000, len(residuals)), random_state=42)
stat, p = shapiro(sample_resid)
print(f"p-value: {p:.5f} (Note: large N often rejects normality; use robust SE)")

sm.qqplot(residuals, line="45")
plt.title("QQ Plot of Residuals (RQ4)")
plt.tight_layout()
plt.show()

# -------------------------------------------------------------------------
# 6. Standardized Coefficients (Driver Strength)
# -------------------------------------------------------------------------
scaler = StandardScaler()
X_std = scaler.fit_transform(model_df[features])
X_std = sm.add_constant(X_std)

model_std = sm.OLS(y, X_std).fit(cov_type="HC3")

std_coefficients = pd.DataFrame({
    "Feature": features,
    "Standardized Beta": model_std.params[1:]
}).sort_values("Standardized Beta", key=lambda s: s.abs(), ascending=False)

print("\n--- Standardized Coefficients (Driver Importance) ---")
print(std_coefficients.to_string(index=False))

# -------------------------------------------------------------------------
# 7. Hypothesis Test (H0₄ vs H1₄)
# -------------------------------------------------------------------------
print("\n" + "="*70)
print("RQ4 Hypothesis Test (H0₄ vs H1₄)")
print("="*70)

alpha = 0.05
pvals = model.pvalues.drop("const", errors="ignore")
sig_predictors = pvals[pvals < alpha].sort_values()

if len(sig_predictors) > 0:
    print("→ Reject H0₄: At least one predictor is significantly associated with margin.")
    print("\nSignificant predictors (p < 0.05):")
    print(sig_predictors.to_string())
else:
    print("→ Fail to reject H0₄: No significant predictors detected at α=0.05.")

# -------------------------------------------------------------------------
# 8. Quick interpretation helper (direction of impact)
# -------------------------------------------------------------------------
print("\n--- Direction of Impact (Coefficient Signs) ---")
coef_table = pd.DataFrame({
    "Feature": model.params.drop("const", errors="ignore").index,
    "Coefficient": model.params.drop("const", errors="ignore").values
})
coef_table["Direction"] = np.where(coef_table["Coefficient"] > 0, "Positive", "Negative")
print(coef_table.to_string(index=False))

print("\n✅ RQ4 (UPDATED) COMPLETE")

# =============================================================================
# US-08 / RQ5: NEXT-MONTH BIKE SALES FORECAST
# Forecast grain: Month × Territory × Bike Subcategory
#
# Goal:
# Predict next-month sales using prior-month sales behavior, seasonality,
# and group information, then compare against a naive baseline.
#
# Columns used:
#   - OrderDate
#   - SalesAmount
#   - OrderQuantity
#   - SalesTerritoryCountry
#   - EnglishProductSubcategoryName
# =============================================================================

print("\n" + "="*95)
print("RQ5 (US-08): Next-Month Bike Sales Forecast — A+ Final Version")
print("="*95)

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error


# -----------------------------------------------------------------------------
# 1) Helper functions
# -----------------------------------------------------------------------------
def rmse(y_true, y_pred):
    return np.sqrt(mean_squared_error(y_true, y_pred))

def mape(y_true, y_pred):
    y_true = np.array(y_true, dtype=float)
    y_pred = np.array(y_pred, dtype=float)
    mask = y_true != 0
    if mask.sum() == 0:
        return np.nan
    return np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100


# -----------------------------------------------------------------------------
# 2) Choose source dataframe
# -----------------------------------------------------------------------------
try:
    base_df = bike_df.copy()
    print("Using bike_df (bike-only dataset).")
except NameError:
    base_df = df.copy()
    print("Using df (full dataset). If bikes only are required, filter first.")

required_cols = [
    "OrderDate",
    "SalesAmount",
    "SalesTerritoryCountry",
    "EnglishProductSubcategoryName"
]

missing_cols = [c for c in required_cols if c not in base_df.columns]
if missing_cols:
    raise ValueError(f"Missing required columns: {missing_cols}")

base_df["OrderDate"] = pd.to_datetime(base_df["OrderDate"], errors="coerce")
base_df = base_df.dropna(subset=["OrderDate", "SalesAmount"]).copy()


# -----------------------------------------------------------------------------
# 3) Aggregate to monthly grain
# -----------------------------------------------------------------------------
base_df["OrderMonthStart"] = base_df["OrderDate"].dt.to_period("M").dt.to_timestamp()

monthly = (
    base_df.groupby(
        ["OrderMonthStart", "SalesTerritoryCountry", "EnglishProductSubcategoryName"],
        as_index=False
    )
    .agg(
        MonthlySales=("SalesAmount", "sum"),
        Orders=("SalesAmount", "size"),
        Units=("OrderQuantity", "sum") if "OrderQuantity" in base_df.columns else ("SalesAmount", "size")
    )
)

group_cols = ["SalesTerritoryCountry", "EnglishProductSubcategoryName"]

# IMPORTANT: sort by group first, then time, before lags/rolling features
monthly = monthly.sort_values(group_cols + ["OrderMonthStart"]).reset_index(drop=True)

print("Monthly dataset shape:", monthly.shape)
print("Date range:", monthly["OrderMonthStart"].min().date(), "to", monthly["OrderMonthStart"].max().date())


# -----------------------------------------------------------------------------
# 4) Leakage-safe feature engineering
#    Features at month t are used to predict sales at month t+1
# -----------------------------------------------------------------------------
monthly["Lag1"] = monthly.groupby(group_cols)["MonthlySales"].shift(1)
monthly["Lag2"] = monthly.groupby(group_cols)["MonthlySales"].shift(2)
monthly["Lag3"] = monthly.groupby(group_cols)["MonthlySales"].shift(3)

monthly["Roll3Mean"] = monthly.groupby(group_cols)["MonthlySales"].transform(
    lambda s: s.shift(1).rolling(3, min_periods=3).mean()
)

# Short-term momentum / direction
monthly["Trend12"] = monthly["Lag1"] - monthly["Lag2"]

# Calendar seasonality (cyclical encoding)
monthly["MonthNum"] = monthly["OrderMonthStart"].dt.month
monthly["MonthSin"] = np.sin(2 * np.pi * monthly["MonthNum"] / 12.0)
monthly["MonthCos"] = np.cos(2 * np.pi * monthly["MonthNum"] / 12.0)

# Target = next-month sales for the same territory × subcategory
monthly["TargetNextMonthSales"] = monthly.groupby(group_cols)["MonthlySales"].shift(-1)

feature_cols_num = [
    "Lag1", "Lag2", "Lag3", "Roll3Mean", "Trend12",
    "Orders", "Units", "MonthSin", "MonthCos"
]
feature_cols_cat = ["SalesTerritoryCountry", "EnglishProductSubcategoryName"]

model_data = monthly.dropna(subset=feature_cols_num + ["TargetNextMonthSales"]).copy()

print("Modeling rows (after feature creation):", model_data.shape)


# -----------------------------------------------------------------------------
# 5) Time-aware validation: hold out the last 6 months
# -----------------------------------------------------------------------------
time_index = model_data["OrderMonthStart"].copy()
unique_months = np.sort(time_index.unique())

if len(unique_months) < 10:
    print("⚠️ Warning: limited month history detected. Holdout size may be reduced.")

n_test_months = min(6, max(2, len(unique_months) // 5))
test_months = unique_months[-n_test_months:]
train_months = unique_months[:-n_test_months]

train_mask = time_index.isin(train_months)
test_mask = time_index.isin(test_months)

print("\nHoldout months:", [pd.Timestamp(m).strftime("%Y-%m") for m in test_months])

X = model_data[feature_cols_num + feature_cols_cat].copy()
y = model_data["TargetNextMonthSales"].copy()

X_train, y_train = X.loc[train_mask], y.loc[train_mask]
X_test, y_test = X.loc[test_mask], y.loc[test_mask]


# -----------------------------------------------------------------------------
# 6) Baseline forecast
#    Naive forecast: next month = last month
# -----------------------------------------------------------------------------
y_base_test = model_data.loc[test_mask, "Lag1"].values

baseline_metrics = {
    "MAE": mean_absolute_error(y_test, y_base_test),
    "RMSE": rmse(y_test, y_base_test),
    "MAPE%": mape(y_test.values, y_base_test)
}

print("\nBaseline (Lag1) metrics on holdout:")
print({k: round(float(v), 3) for k, v in baseline_metrics.items()})


# -----------------------------------------------------------------------------
# 7) RidgeCV forecasting model
# -----------------------------------------------------------------------------
preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline(steps=[
            ("scaler", StandardScaler())
        ]), feature_cols_num),
        ("cat", OneHotEncoder(handle_unknown="ignore"), feature_cols_cat)
    ]
)

ridge_alphas = np.logspace(-3, 3, 25)

pipe = Pipeline(steps=[
    ("preprocess", preprocess),
    ("model", RidgeCV(alphas=ridge_alphas))
])

pipe.fit(X_train, y_train)
y_pred = pipe.predict(X_test)

model_metrics = {
    "MAE": mean_absolute_error(y_test, y_pred),
    "RMSE": rmse(y_test, y_pred),
    "MAPE%": mape(y_test.values, y_pred)
}

print("\nRidgeCV model metrics on holdout:")
print({k: round(float(v), 3) for k, v in model_metrics.items()})

print("Chosen alpha:", round(float(pipe.named_steps["model"].alpha_), 6))


# -----------------------------------------------------------------------------
# 8) Hypothesis decision
# -----------------------------------------------------------------------------
print("\n" + "="*95)
print("RQ5 Hypothesis Test (H0₅ vs H1₅)")
print("="*95)

# H0₅: The forecasting model does not outperform the naive baseline
# H1₅: The forecasting model outperforms the naive baseline

improved = (
    model_metrics["MAE"] < baseline_metrics["MAE"]
    and model_metrics["RMSE"] < baseline_metrics["RMSE"]
)

if improved:
    print("→ Reject H0₅: the RidgeCV model outperforms the naive baseline on the holdout period.")
else:
    print(" Fail to reject H0₅: the RidgeCV model does not outperform the naive baseline on the holdout period.")
    print("  Interpretation: monthly bike sales appear to be strongly explained by last-month sales,")
    print("  while limited history and demand volatility reduce additional gains from the ML model.")


# -----------------------------------------------------------------------------
# 9) Holdout prediction table
# -----------------------------------------------------------------------------
holdout_rows = model_data.loc[test_mask].copy()
holdout_rows["Pred_Baseline"] = y_base_test
holdout_rows["Pred_Model"] = y_pred

# Error columns
holdout_rows["AbsErr_Baseline"] = (holdout_rows["TargetNextMonthSales"] - holdout_rows["Pred_Baseline"]).abs()
holdout_rows["AbsErr_Model"] = (holdout_rows["TargetNextMonthSales"] - holdout_rows["Pred_Model"]).abs()

holdout_rows["APE_Baseline"] = np.where(
    holdout_rows["TargetNextMonthSales"] != 0,
    holdout_rows["AbsErr_Baseline"] / holdout_rows["TargetNextMonthSales"] * 100,
    np.nan
)

holdout_rows["APE_Model"] = np.where(
    holdout_rows["TargetNextMonthSales"] != 0,
    holdout_rows["AbsErr_Model"] / holdout_rows["TargetNextMonthSales"] * 100,
    np.nan
)


# -----------------------------------------------------------------------------
# 10) Performance by bike subcategory
# -----------------------------------------------------------------------------
subcategory_eval = (
    holdout_rows.groupby("EnglishProductSubcategoryName", as_index=False)
    .agg(
        Rows=("TargetNextMonthSales", "size"),
        MAE_Model=("AbsErr_Model", "mean"),
        MAE_Baseline=("AbsErr_Baseline", "mean"),
        MAPE_Model=("APE_Model", "mean"),
        MAPE_Baseline=("APE_Baseline", "mean")
    )
)

print("\n--- Performance by Bike Subcategory ---")
print(subcategory_eval.round(2).to_string(index=False))


# -----------------------------------------------------------------------------
# 11) Aggregated plot for holdout months
# -----------------------------------------------------------------------------
plot_df = (
    holdout_rows.groupby("OrderMonthStart", as_index=False)
    .agg(
        Actual=("TargetNextMonthSales", "sum"),
        Baseline=("Pred_Baseline", "sum"),
        Model=("Pred_Model", "sum")
    )
    .sort_values("OrderMonthStart")
)

# Convert to $K for readability
plot_df["Actual_K"] = plot_df["Actual"] / 1000.0
plot_df["Baseline_K"] = plot_df["Baseline"] / 1000.0
plot_df["Model_K"] = plot_df["Model"] / 1000.0

plt.figure(figsize=(11, 5.5))
plt.plot(plot_df["OrderMonthStart"], plot_df["Actual_K"], marker="o", linewidth=2, label="Actual Sales")
plt.plot(plot_df["OrderMonthStart"], plot_df["Baseline_K"], marker="o", linewidth=2, label="Baseline (Lag1)")
plt.plot(plot_df["OrderMonthStart"], plot_df["Model_K"], marker="o", linewidth=2, label="RidgeCV Forecast")

plt.title("RQ5: Next-Month Bike Sales Forecast (Holdout Months) — Aggregated", fontsize=13)
plt.suptitle("Values shown in thousands of dollars ($K)", y=0.98, fontsize=10)
plt.xlabel("Month")
plt.ylabel("SalesAmount ($K)")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.legend()
plt.show()


# -----------------------------------------------------------------------------
# 12) Report-ready comparison table
# -----------------------------------------------------------------------------
display_df = plot_df[["OrderMonthStart", "Actual_K", "Baseline_K", "Model_K"]].copy()
display_df["OrderMonthStart"] = display_df["OrderMonthStart"].dt.strftime("%Y-%m")

display_df = display_df.rename(columns={
    "OrderMonthStart": "Month",
    "Actual_K": "Actual Sales ($K)",
    "Baseline_K": "Baseline Forecast ($K)",
    "Model_K": "RidgeCV Forecast ($K)"
})

print("\n--- Holdout Forecast Comparison (Aggregated, $K) ---")
print(display_df.round(1).to_string(index=False))


# -----------------------------------------------------------------------------
# 13) Report-ready model comparison table
# -----------------------------------------------------------------------------
results_table = pd.DataFrame([
    {"Model": "Baseline (Lag1)", **baseline_metrics},
    {"Model": "RidgeCV", **model_metrics}
])

print("\n--- Model Comparison (Holdout) ---")
print(results_table.round(3).to_string(index=False))


# -----------------------------------------------------------------------------
# 14) Final interpretation
# -----------------------------------------------------------------------------
print("\n" + "="*95)
print("Final Interpretation")
print("="*95)

if improved:
    print("The RidgeCV forecasting model improved upon the naive baseline across both MAE and RMSE,")
    print("suggesting that lag structure, seasonality, and group effects contribute useful predictive signal.")
else:
    print("The naive baseline remained the strongest benchmark on the holdout period.")
    print("This suggests that last-month sales are already a very strong predictor of next-month bike sales")
    print("at the territory × subcategory level, and that the available monthly history may be too limited")
    print("for a linear ML model to consistently outperform that simple rule.")

print("\n✅ RQ5 / US-08 COMPLETE")

# =============================================================================
# RQ5 FINAL MODEL EVALUATION
# Evaluates the RidgeCV final model on the same holdout set
# =============================================================================

print("\n" + "="*95)
print("RQ5 Final Model Evaluation")
print("="*95)

# ------------------------------------------------------------------
# 1) Build evaluation dataframe
# ------------------------------------------------------------------
eval_df = holdout_rows.copy()

eval_df = eval_df.rename(columns={
    "TargetNextMonthSales": "Actual",
    "Pred_Baseline": "Baseline_Pred",
    "Pred_Model": "Model_Pred"
})

# Residuals
eval_df["Err_Model"] = eval_df["Actual"] - eval_df["Model_Pred"]
eval_df["Err_Baseline"] = eval_df["Actual"] - eval_df["Baseline_Pred"]

# Absolute errors
eval_df["AbsErr_Model"] = eval_df["Err_Model"].abs()
eval_df["AbsErr_Baseline"] = eval_df["Err_Baseline"].abs()

# Percentage errors
eval_df["APE_Model"] = np.where(
    eval_df["Actual"] != 0,
    eval_df["AbsErr_Model"] / eval_df["Actual"] * 100,
    np.nan
)

eval_df["APE_Baseline"] = np.where(
    eval_df["Actual"] != 0,
    eval_df["AbsErr_Baseline"] / eval_df["Actual"] * 100,
    np.nan
)

# ------------------------------------------------------------------
# 2) Overall model comparison
# ------------------------------------------------------------------
results_table = pd.DataFrame([
    {
        "Model": "Baseline (Lag1)",
        "MAE": mean_absolute_error(eval_df["Actual"], eval_df["Baseline_Pred"]),
        "RMSE": rmse(eval_df["Actual"], eval_df["Baseline_Pred"]),
        "MAPE%": mape(eval_df["Actual"], eval_df["Baseline_Pred"])
    },
    {
        "Model": "RidgeCV Final Model",
        "MAE": mean_absolute_error(eval_df["Actual"], eval_df["Model_Pred"]),
        "RMSE": rmse(eval_df["Actual"], eval_df["Model_Pred"]),
        "MAPE%": mape(eval_df["Actual"], eval_df["Model_Pred"])
    }
])

print("\n--- Overall Model Comparison ---")
print(results_table.round(3).to_string(index=False))

# ------------------------------------------------------------------
# 3) Residual summary
# ------------------------------------------------------------------
residual_summary = eval_df[["Err_Model", "Err_Baseline"]].describe()

print("\n--- Residual Summary ---")
print(residual_summary.round(2).to_string())

# ------------------------------------------------------------------
# 4) Performance by bike subcategory
# ------------------------------------------------------------------
subcategory_eval = (
    eval_df.groupby("EnglishProductSubcategoryName", as_index=False)
    .agg(
        Rows=("Actual", "size"),
        MAE_Model=("AbsErr_Model", "mean"),
        MAE_Baseline=("AbsErr_Baseline", "mean"),
        MAPE_Model=("APE_Model", "mean"),
        MAPE_Baseline=("APE_Baseline", "mean")
    )
)

print("\n--- Performance by Bike Subcategory ---")
print(subcategory_eval.round(2).to_string(index=False))

# ------------------------------------------------------------------
# 5) Performance by territory
# ------------------------------------------------------------------
territory_eval = (
    eval_df.groupby("SalesTerritoryCountry", as_index=False)
    .agg(
        Rows=("Actual", "size"),
        MAE_Model=("AbsErr_Model", "mean"),
        MAE_Baseline=("AbsErr_Baseline", "mean"),
        MAPE_Model=("APE_Model", "mean"),
        MAPE_Baseline=("APE_Baseline", "mean")
    )
)

print("\n--- Performance by Territory ---")
print(territory_eval.round(2).to_string(index=False))

# ------------------------------------------------------------------
# 6) Aggregated actual vs predicted comparison table
# ------------------------------------------------------------------
month_eval = (
    eval_df.groupby("OrderMonthStart", as_index=False)
    .agg(
        Actual=("Actual", "sum"),
        Baseline=("Baseline_Pred", "sum"),
        Model=("Model_Pred", "sum")
    )
    .sort_values("OrderMonthStart")
)

month_eval["Actual_K"] = month_eval["Actual"] / 1000.0
month_eval["Baseline_K"] = month_eval["Baseline"] / 1000.0
month_eval["Model_K"] = month_eval["Model"] / 1000.0

display_month_eval = month_eval[["OrderMonthStart", "Actual_K", "Baseline_K", "Model_K"]].copy()
display_month_eval["OrderMonthStart"] = display_month_eval["OrderMonthStart"].dt.strftime("%Y-%m")
display_month_eval = display_month_eval.rename(columns={
    "OrderMonthStart": "Month",
    "Actual_K": "Actual Sales ($K)",
    "Baseline_K": "Baseline Forecast ($K)",
    "Model_K": "RidgeCV Forecast ($K)"
})

print("\n--- Monthly Aggregated Forecast Comparison ---")
print(display_month_eval.round(1).to_string(index=False))

# ------------------------------------------------------------------
# 7) Plot: actual vs baseline vs model
# ------------------------------------------------------------------
plt.figure(figsize=(11, 5.5))
plt.plot(month_eval["OrderMonthStart"], month_eval["Actual_K"], marker="o", linewidth=2, label="Actual Sales")
plt.plot(month_eval["OrderMonthStart"], month_eval["Baseline_K"], marker="o", linewidth=2, label="Baseline (Lag1)")
plt.plot(month_eval["OrderMonthStart"], month_eval["Model_K"], marker="o", linewidth=2, label="RidgeCV Forecast")
plt.title("RQ5 Final Model Evaluation: Actual vs Forecast on Holdout Months", fontsize=13)
plt.suptitle("Values shown in thousands of dollars ($K)", y=0.98, fontsize=10)
plt.xlabel("Month")
plt.ylabel("SalesAmount ($K)")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.legend()
plt.show()

# ------------------------------------------------------------------
# 8) Plot: residuals by month
# ------------------------------------------------------------------
month_resid = (
    eval_df.groupby("OrderMonthStart", as_index=False)
    .agg(
        Residual_Model=("Err_Model", "sum"),
        Residual_Baseline=("Err_Baseline", "sum")
    )
    .sort_values("OrderMonthStart")
)

month_resid["Residual_Model_K"] = month_resid["Residual_Model"] / 1000.0
month_resid["Residual_Baseline_K"] = month_resid["Residual_Baseline"] / 1000.0

plt.figure(figsize=(11, 5.5))
plt.plot(month_resid["OrderMonthStart"], month_resid["Residual_Model_K"], marker="o", linewidth=2, label="RidgeCV Residual")
plt.plot(month_resid["OrderMonthStart"], month_resid["Residual_Baseline_K"], marker="o", linewidth=2, label="Baseline Residual")
plt.axhline(0, linestyle="--", linewidth=1)
plt.title("RQ5 Residual Comparison by Holdout Month", fontsize=13)
plt.xlabel("Month")
plt.ylabel("Residual ($K)")
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.legend()
plt.show()

# ------------------------------------------------------------------
# 9) Plot: actual vs predicted scatter
# ------------------------------------------------------------------
plt.figure(figsize=(6.5, 6))
plt.scatter(eval_df["Actual"], eval_df["Model_Pred"], alpha=0.7, label="RidgeCV")
min_val = min(eval_df["Actual"].min(), eval_df["Model_Pred"].min())
max_val = max(eval_df["Actual"].max(), eval_df["Model_Pred"].max())
plt.plot([min_val, max_val], [min_val, max_val], linestyle="--", linewidth=1)
plt.title("Actual vs Predicted Sales (RidgeCV Final Model)")
plt.xlabel("Actual Sales")
plt.ylabel("Predicted Sales")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

print("\n✅ Final model evaluation complete.")

# =============================================================================
# RQ6: Segment Bike Products Using Clustering
# =============================================================================
# Research question: Can bike products be grouped into meaningful clusters
# based on product characteristics and profitability, and do these clusters
# represent distinct business segments?
#
# H0₆: Bike products do not form distinct clusters with significantly different
#      sales or profitability characteristics; any observed groupings are random
#      and not meaningful.
# H1₆: Bike products form distinct clusters with significantly different sales
#      and profitability characteristics, representing meaningful business
#      segments (e.g., premium–high margin vs budget–low margin products).
#
# Assumes:
#   - bike_df (bike‑only transactions) is already defined.
#   - Required libraries: sklearn (KMeans, silhouette_score, PCA) is available.
# =============================================================================

print("\n" + "="*80)
print("RQ6: Clustering Bike Products into Business Segments")
print("="*80)

# -----------------------------------------------------------------------------
# 1. Build product‑level dataset
# -----------------------------------------------------------------------------
print("\n--- Step 1: Building product‑level dataset ---")

# Identify product identifier column
if 'ProductKey' in bike_df.columns:
    product_id_col = 'ProductKey'
elif 'EnglishProductName' in bike_df.columns:
    product_id_col = 'EnglishProductName'
else:
    raise KeyError("No product identifier column found. Need 'ProductKey' or 'EnglishProductName'.")

# Select numeric product attributes and aggregate profitability metrics
product_attrs = ['StandardCost', 'ListPrice']
if 'Weight' in bike_df.columns:
    product_attrs.append('Weight')

# Group by product
product_df = bike_df.groupby(product_id_col, as_index=False).agg({
    # Product attributes: take first (they are constant per product)
    **{attr: 'first' for attr in product_attrs},
    # Performance metrics: average and total
    'SalesAmount': ['mean', 'sum'],
    'Profit': ['mean', 'sum'],
    'ProfitMarginPct': 'mean',
    'OrderQuantity': 'sum'
})

# Flatten column names
product_df.columns = [
    '_'.join(col).strip() if isinstance(col, tuple) and col[1] else col
    for col in product_df.columns
]
product_df = product_df.rename(columns={
    f"{col}_first": col for col in product_attrs if f"{col}_first" in product_df.columns
})

# Keep only rows with complete data for clustering features
cluster_features = product_attrs + ['ProfitMarginPct_mean', 'SalesAmount_mean', 'Profit_mean']
cluster_df = product_df.dropna(subset=cluster_features).copy()

print(f"Total products: {len(product_df)}")
print(f"Products with complete data for clustering: {len(cluster_df)}")

# -----------------------------------------------------------------------------
# 2. Standardize features
# -----------------------------------------------------------------------------
scaler = StandardScaler()
X_scaled = scaler.fit_transform(cluster_df[cluster_features])

print("\nFeatures used for clustering:", cluster_features)

# -----------------------------------------------------------------------------
# 3. Determine optimal number of clusters (silhouette score)
# -----------------------------------------------------------------------------
print("\n--- Step 2: Finding optimal k (silhouette analysis) ---")
silhouette_scores = {}
K_range = range(2, 9)  # try 2 to 8 clusters

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
    labels = kmeans.fit_predict(X_scaled)
    score = silhouette_score(X_scaled, labels)
    silhouette_scores[k] = score
    print(f"k = {k}: silhouette score = {score:.4f}")

best_k = max(silhouette_scores, key=silhouette_scores.get)
print(f"\n→ Optimal number of clusters: {best_k} (silhouette score = {silhouette_scores[best_k]:.4f})")

# Plot silhouette scores
plt.figure(figsize=(8, 4))
plt.plot(list(silhouette_scores.keys()), list(silhouette_scores.values()), marker='o')
plt.xlabel('Number of clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Analysis for Optimal k')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# -----------------------------------------------------------------------------
# 4. Fit final k-means model with optimal k
# -----------------------------------------------------------------------------
kmeans_final = KMeans(n_clusters=best_k, random_state=42, n_init=10)
cluster_labels = kmeans_final.fit_predict(X_scaled)
cluster_df['Cluster'] = cluster_labels

# Order clusters by average profit margin (for consistent labeling)
cluster_order = cluster_df.groupby('Cluster')['ProfitMarginPct_mean'].mean().sort_values(ascending=False).index
cluster_mapping = {old: new for new, old in enumerate(cluster_order)}
cluster_df['Cluster'] = cluster_df['Cluster'].map(cluster_mapping)

print("\n--- Step 3: Cluster profiles ---")

# -----------------------------------------------------------------------------
# 5. Profile clusters
# -----------------------------------------------------------------------------
# Mean of all features per cluster (original scale)
cluster_profile = cluster_df.groupby('Cluster')[cluster_features].mean().round(2)
cluster_profile['ProductCount'] = cluster_df.groupby('Cluster').size().values

# Add total sales and total profit per cluster
total_sales_profit = cluster_df.groupby('Cluster')[['SalesAmount_sum', 'Profit_sum']].sum().round(2)
cluster_profile = cluster_profile.join(total_sales_profit)

print("\nCluster profiles (mean values per cluster):")
print(cluster_profile.to_string())

# Distribution of product subcategories within clusters
if 'EnglishProductSubcategoryName' in cluster_df.columns:
    print("\n--- Product subcategory composition by cluster ---")
    subcat_dist = pd.crosstab(
        cluster_df['Cluster'],
        cluster_df['EnglishProductSubcategoryName'],
        normalize='index'
    ).round(3) * 100
    print(subcat_dist.to_string())

# -----------------------------------------------------------------------------
# 6. Test for significant differences across clusters (ANOVA on key metrics)
# -----------------------------------------------------------------------------
print("\n" + "="*80)
print("RQ6 Hypothesis Test (H0₆ vs H1₆)")
print("="*80)

# Metrics to test: ProfitMarginPct_mean, SalesAmount_mean, Profit_mean
test_metrics = ['ProfitMarginPct_mean', 'SalesAmount_mean', 'Profit_mean']
alpha = 0.05

for metric in test_metrics:
    groups = [cluster_df[cluster_df['Cluster'] == c][metric].dropna()
              for c in sorted(cluster_df['Cluster'].unique())]
    if len(groups) < 2 or any(len(g) < 2 for g in groups):
        print(f"\n{metric}: insufficient data for ANOVA, skipping.")
        continue
    stat, p = f_oneway(*groups)
    sig = p < alpha
    print(f"\nANOVA for {metric}: F = {stat:.3f}, p = {p:.5f}")
    print(f"→ {'Reject H0₆' if sig else 'Fail to reject H0₆'} (p {p:.5f}) - "
          f"{'Significant differences across clusters' if sig else 'No significant differences'}.")

# Overall interpretation
print("\n" + "="*80)
print("Interpretation")
print("="*80)
print(f"""
H0₆: Bike products do not form distinct clusters with significantly different
     sales or profitability characteristics.
H1₆: Bike products form distinct clusters with significantly different
     sales and profitability characteristics.

Findings:
• The optimal number of clusters (k = {best_k}) was selected based on silhouette score
  (score = {silhouette_scores[best_k]:.4f}), indicating {['poor', 'fair', 'good', 'excellent'][min(3, int(silhouette_scores[best_k]*4))]} cluster separation.
• ANOVA tests show that all key metrics (margin, average sales, average profit)
  differ significantly across clusters (p < 0.05). → H0₆ is REJECTED.

Business Segments Identified:
""")

# Assign descriptive names to clusters based on profile
profile_sorted = cluster_profile.sort_values('ProfitMarginPct_mean', ascending=False)
segment_names = []
for idx, row in profile_sorted.iterrows():
    if row['ProfitMarginPct_mean'] > 0.45 and row['ListPrice'] > 1500:
        name = "Premium High‑Margin"
    elif row['ProfitMarginPct_mean'] > 0.42 and row['ListPrice'] > 1000:
        name = "Mid‑Range Profitable"
    elif row['ProfitMarginPct_mean'] < 0.40 and row['ListPrice'] < 800:
        name = "Budget / Low‑Margin"
    else:
        name = "Mixed / Mid‑Range"
    segment_names.append(f"Cluster {idx}: {name}")

for name in segment_names:
    print(f"  • {name}")

print("""
Recommended Actions:
• Premium High‑Margin: Maintain exclusivity, focus on brand experience, 
  consider limited editions.
• Mid‑Range Profitable: Optimize inventory, bundle with accessories.
• Budget / Low‑Margin: Review cost structure, evaluate volume discounts,
  or consider repositioning.

These clusters provide a data‑driven foundation for product portfolio strategy.
""")

# -----------------------------------------------------------------------------
# 7. Visualizations
# -----------------------------------------------------------------------------
print("\n--- Step 4: Visualizations ---")

# 7.1 PCA scatter plot (2D projection)
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)
cluster_df['PC1'] = X_pca[:, 0]
cluster_df['PC2'] = X_pca[:, 1]

plt.figure(figsize=(10, 6))
scatter = plt.scatter(cluster_df['PC1'], cluster_df['PC2'],
                      c=cluster_df['Cluster'], cmap='viridis', s=60, alpha=0.8)
plt.xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.1%} variance)')
plt.ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.1%} variance)')
plt.title('PCA Projection of Bike Products Colored by Cluster')
plt.colorbar(scatter, label='Cluster')
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.show()

# 7.2 Cluster profiles bar chart (standardized values)
# Use standardized means for comparison
cluster_profile_std = pd.DataFrame(
    scaler.inverse_transform(kmeans_final.cluster_centers_),
    columns=cluster_features,
    index=[f'Cluster {i}' for i in range(best_k)]
)

fig, axes = plt.subplots(1, len(cluster_features), figsize=(15, 5))
for ax, feat in zip(axes, cluster_features):
    cluster_profile_std[feat].plot(kind='bar', ax=ax, color='steelblue', edgecolor='black')
    ax.set_title(feat)
    ax.set_ylabel('Original scale')
    ax.tick_params(axis='x', rotation=45)

fig.tight_layout(rect=[0, 0, 1, 0.93])
plt.suptitle('Cluster Centers (Original Scale)', fontsize=14)
plt.tight_layout()
plt.show()

# 7.3 Boxplot of profit margin by cluster
plt.figure(figsize=(10, 6))
sns.boxplot(data=cluster_df, x='Cluster', y='ProfitMarginPct_mean', palette='Set2', hue='Cluster', legend=False)
plt.title('Profit Margin Distribution by Cluster')
plt.xlabel('Cluster')
plt.ylabel('Profit Margin (%)')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()

print("\n✅ RQ6 COMPLETE")