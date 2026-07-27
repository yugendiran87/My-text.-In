"""
Data Cleaning & Reporting Automation
-------------------------------------
Automates the cleaning of a messy customer-orders dataset and logs every
action taken so the process is auditable and repeatable on new batches.

Pipeline:
    1. Load raw data (here: a deliberately messy synthetic dataset)
    2. Profile it: missing values, duplicates, inconsistent formatting, outliers
    3. Clean it with logged, reusable functions
    4. Save the cleaned data + a machine-readable cleaning log
    5. Generate visual before/after summaries (feeds the Word report)

Run this file, then run `generate_report.py` to turn its output into an
automated Word report.
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

RNG = np.random.default_rng(11)
OUT_DIR = "/home/claude"
GOLD, TEAL, CORAL, INK, MUTE = "#B8862B", "#2E5C55", "#B24A32", "#22261F", "#8A8571"

LOG = []  # (step, detail, rows_affected)


def log(step, detail, rows_affected=None):
    LOG.append({"step": step, "detail": detail, "rows_affected": rows_affected})
    tag = f" ({rows_affected} rows)" if rows_affected is not None else ""
    print(f"  - {step}: {detail}{tag}")


# ---------------------------------------------------------------------
# 1. GENERATE A DELIBERATELY MESSY DATASET
# Replace this block with: df = pd.read_csv("your_export.csv")
# ---------------------------------------------------------------------
def generate_messy_orders(n=500):
    names = ["  Alice Chen", "bob martinez", "CARLA DIAZ", "Dev Patel ",
              "Elena Petrova", "farid hossain", "Grace Kim", "Hiro Tanaka"]
    countries = ["USA", "usa", "U.S.A.", "United States", "Canada", "CANADA", "UK", "United Kingdom"]
    date_formats = ["%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y"]

    rows = []
    for i in range(n):
        d = pd.Timestamp("2026-01-01") + pd.Timedelta(days=int(RNG.integers(0, 200)))
        fmt = date_formats[RNG.integers(0, len(date_formats))]
        rows.append({
            "order_id": f"ORD{2000 + i}",
            "customer_name": names[RNG.integers(0, len(names))],
            "country": countries[RNG.integers(0, len(countries))],
            "order_date": d.strftime(fmt),
            "quantity": int(RNG.integers(1, 12)),
            "unit_price": round(float(RNG.normal(45, 12)), 2),
        })
    df = pd.DataFrame(rows)
    df["order_total"] = (df["quantity"] * df["unit_price"]).round(2)

    # Inject the mess
    miss_idx = RNG.choice(n, size=28, replace=False)
    df.loc[miss_idx[:15], "unit_price"] = np.nan
    df.loc[miss_idx[15:], "country"] = np.nan
    dup_rows = df.sample(12, random_state=3)
    df = pd.concat([df, dup_rows], ignore_index=True)
    outlier_idx = RNG.choice(len(df), size=6, replace=False)
    df.loc[outlier_idx, "unit_price"] = df.loc[outlier_idx, "unit_price"].fillna(45) * RNG.uniform(15, 25)
    neg_idx = RNG.choice(len(df), size=4, replace=False)
    df.loc[neg_idx, "quantity"] = -abs(df.loc[neg_idx, "quantity"])
    return df.sample(frac=1, random_state=1).reset_index(drop=True)


raw = generate_messy_orders()
raw.to_csv(f"{OUT_DIR}/orders_raw.csv", index=False)

# ---------------------------------------------------------------------
# 2. PROFILE THE RAW DATA
# ---------------------------------------------------------------------
print("STEP 1 — Profiling raw data")
raw_missing = raw.isna().sum()
raw_dupes = raw.duplicated(subset=["order_id"]).sum() + raw.duplicated(
    subset=[c for c in raw.columns if c != "order_id"]
).sum()
print(f"  Rows: {len(raw)} | Missing cells: {raw_missing.sum()} | "
      f"Likely duplicate rows: {raw.duplicated().sum()}")
missing_before = raw.isna().sum()

# ---------------------------------------------------------------------
# 3. CLEAN — every step logged
# ---------------------------------------------------------------------
print("\nSTEP 2 — Cleaning")
df = raw.copy()

# 3a. Remove exact duplicate rows
before = len(df)
df = df.drop_duplicates()
log("Remove duplicate rows", "exact duplicate rows dropped", before - len(df))

# 3b. Standardize text fields: trim whitespace, fix case
df["customer_name"] = df["customer_name"].str.strip().str.title()
log("Standardize names", "trimmed whitespace, applied title case", len(df))

# 3c. Normalize inconsistent category values (country naming)
country_map = {
    "usa": "United States", "u.s.a.": "United States", "united states": "United States",
    "canada": "Canada", "uk": "United Kingdom", "united kingdom": "United Kingdom",
}
before_unique = df["country"].nunique(dropna=True)
df["country"] = df["country"].str.strip().str.lower().map(country_map).fillna(df["country"])
after_unique = df["country"].nunique(dropna=True)
log("Normalize categories", f"country values consolidated from {before_unique} to {after_unique} variants")

# 3d. Parse inconsistent date formats
def parse_any_date(s):
    if pd.isna(s):
        return pd.NaT
    for fmt in ("%Y-%m-%d", "%m/%d/%Y", "%d-%b-%Y"):
        try:
            return pd.to_datetime(s, format=fmt)
        except ValueError:
            continue
    return pd.to_datetime(s, errors="coerce")

df["order_date"] = df["order_date"].apply(parse_any_date)
log("Parse dates", "reconciled 3 inconsistent date formats into a single datetime column")

# 3e. Handle missing values (median impute price, flag missing country)
missing_price = df["unit_price"].isna().sum()
median_price = df["unit_price"].median()
df["unit_price"] = df["unit_price"].fillna(median_price)
log("Impute missing unit_price", f"filled with column median (${median_price:.2f})", missing_price)

missing_country = df["country"].isna().sum()
df["country"] = df["country"].fillna("Unknown")
log("Handle missing country", "labeled 'Unknown' rather than dropped", missing_country)

# 3f. Fix invalid values (negative quantities are data-entry errors, not returns here)
invalid_qty = (df["quantity"] < 0).sum()
df["quantity"] = df["quantity"].abs()
log("Fix invalid quantities", "corrected negative quantities (data-entry sign errors)", invalid_qty)

# 3g. Recompute dependent column + cap extreme outliers (IQR method)
df["order_total"] = (df["quantity"] * df["unit_price"]).round(2)
q1, q3 = df["unit_price"].quantile([0.25, 0.75])
iqr = q3 - q1
upper_bound = q3 + 1.5 * iqr
outliers = (df["unit_price"] > upper_bound).sum()
df.loc[df["unit_price"] > upper_bound, "unit_price"] = upper_bound
df["order_total"] = (df["quantity"] * df["unit_price"]).round(2)
log("Cap price outliers", f"capped values above IQR upper bound (${upper_bound:.2f})", outliers)

# ---------------------------------------------------------------------
# 4. SAVE CLEANED DATA + LOG
# ---------------------------------------------------------------------
df.to_csv(f"{OUT_DIR}/orders_cleaned.csv", index=False)
log_df = pd.DataFrame(LOG)
log_df.to_csv(f"{OUT_DIR}/cleaning_log.csv", index=False)

summary = pd.DataFrame({
    "metric": ["Rows", "Missing cells", "Duplicate rows", "Unique country values", "Negative quantities"],
    "before": [len(raw), int(missing_before.sum()), int(raw.duplicated().sum()),
               int(raw["country"].nunique(dropna=True)), int((raw["quantity"] < 0).sum())],
    "after": [len(df), int(df.isna().sum().sum()), int(df.duplicated().sum()),
              int(df["country"].nunique(dropna=True)), int((df["quantity"] < 0).sum())],
})
summary.to_csv(f"{OUT_DIR}/before_after_summary.csv", index=False)
print("\n=== BEFORE / AFTER SUMMARY ===")
print(summary.to_string(index=False))

# ---------------------------------------------------------------------
# 5. VISUAL SUMMARIES
# ---------------------------------------------------------------------
# 5a. Missing values before vs after
fig, ax = plt.subplots(figsize=(7, 4))
cols = ["unit_price", "country"]
x = np.arange(len(cols))
ax.bar(x - 0.18, [missing_before[c] for c in cols], width=0.36, label="Before", color=CORAL)
ax.bar(x + 0.18, [df[c].isna().sum() for c in cols], width=0.36, label="After", color=TEAL)
ax.set_xticks(x)
ax.set_xticklabels(cols)
ax.set_ylabel("Missing cell count")
ax.set_title("Missing Values: Before vs. After Cleaning")
ax.legend(frameon=False)
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/01_missing_values.png", dpi=150)
plt.close()

# 5b. Unit price distribution before vs after (outlier capping effect)
fig, axes = plt.subplots(1, 2, figsize=(9, 4))
axes[0].boxplot(raw["unit_price"].dropna(), vert=True, patch_artist=True,
                boxprops=dict(facecolor=CORAL, alpha=0.6))
axes[0].set_title("Unit Price — Before")
axes[1].boxplot(df["unit_price"], vert=True, patch_artist=True,
                 boxprops=dict(facecolor=TEAL, alpha=0.6))
axes[1].set_title("Unit Price — After (outliers capped)")
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/02_outlier_capping.png", dpi=150)
plt.close()

# 5c. Rows affected per cleaning step
fig, ax = plt.subplots(figsize=(8, 4.2))
plot_log = log_df.dropna(subset=["rows_affected"])
ax.barh(plot_log["step"], plot_log["rows_affected"], color=GOLD)
ax.set_xlabel("Rows affected")
ax.set_title("Cleaning Actions — Rows Affected per Step")
ax.invert_yaxis()
plt.tight_layout()
plt.savefig(f"{OUT_DIR}/03_cleaning_actions.png", dpi=150)
plt.close()

print("\nSaved data: orders_raw.csv, orders_cleaned.csv, cleaning_log.csv, before_after_summary.csv")
print("Saved charts: 01_missing_values.png, 02_outlier_capping.png, 03_cleaning_actions.png")
