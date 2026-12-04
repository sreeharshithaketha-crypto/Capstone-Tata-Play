"""Part A — Data Foundation: Audit, Clean, Store, Query.

Reads the raw exports from data/raw/, audits them, cleans them, saves
the three clean tables as CSV, loads them into data/tataplay.db and runs
the four SQL queries from sql/queries.sql.

One thing to call out: I don't fill in any missing values here (age,
payment_mode, next_cycle_recharge_inr). Imputation belongs inside the
Part B modeling pipeline *after* the train/validation/test split, so
that no information from test rows can leak back into training.

Run:  python src/part_a.py
"""
import os
import re
import sqlite3

import pandas as pd

RAW = os.path.join("data", "raw")
CLEAN = os.path.join("data", "clean")
DB = os.path.join("data", "tataplay.db")
SQL_FILE = os.path.join("sql", "queries.sql")

# ---------------------------------------------------------------------------
# 1. Load raw tables
# ---------------------------------------------------------------------------
subs_raw = pd.read_csv(os.path.join(RAW, "subscribers.csv"))
rech_raw = pd.read_csv(os.path.join(RAW, "recharges.csv"))
plans_raw = pd.read_csv(os.path.join(RAW, "plans.csv"))

print("=" * 60)
print("PART A — AUDIT OF RAW TABLES")
print("=" * 60)


def audit_frame(df, name):
    """Print shape, dtypes, missing counts and percentages for every column."""
    print(f"\n{name}: shape={df.shape}")
    print("dtypes:")
    print(df.dtypes)
    print("missing per column (count / %):")
    miss = df.isna().sum()
    for col in df.columns:
        n = int(miss[col])
        pct = 100.0 * n / len(df)
        print(f"  {col}: {n} ({pct:.1f}%)")
    return df


audit_frame(subs_raw, "subscribers.csv")
audit_frame(rech_raw, "recharges.csv")

# ---- specific audit figures the brief asks for ---------------------------
print("\n--- Specific audit figures ---")

# subscribers
n_dup_subs = int(subs_raw.duplicated().sum())
n_distinct_sid = subs_raw["subscriber_id"].nunique()
blank_age = int(subs_raw["age"].isna().sum())
# impossible ages: values outside 10-100 (after blanks are treated as missing)
age_col = pd.to_numeric(subs_raw["age"], errors="coerce")
bad_age = int(((age_col < 10) | (age_col > 100)).sum())
blank_pay = int(subs_raw["payment_mode"].isna().sum())
# distinct raw city spellings: treat blank as a value too
city_series = subs_raw["city"].astype(str)
n_city_spellings = city_series.nunique()
# distinct raw auto_renew spellings
auto_series = subs_raw["auto_renew"].astype(str)
n_auto_spellings = auto_series.nunique()
blank_nxt = int(subs_raw["next_cycle_recharge_inr"].isna().sum())

print(f"subscribers — {len(subs_raw)} rows, {n_dup_subs} exact duplicate rows, "
      f"{n_distinct_sid} distinct subscriber_id, {blank_age} blank age, "
      f"{bad_age} age values outside 10-100, {blank_pay} blank payment_mode, "
      f"{n_city_spellings} distinct raw city spellings, {n_auto_spellings} "
      f"distinct raw auto_renew spellings, {blank_nxt} blank next_cycle_recharge_inr")

# recharges
n_dup_rech = int(rech_raw.duplicated().sum())
n_distinct_rid = rech_raw["recharge_id"].nunique()
# amount_inr values that are not plain numbers
amt_series = rech_raw["amount_inr"].astype(str)
non_num_amt = amt_series.map(lambda v: not bool(re.fullmatch(r"-?\d+(\.\d+)?", v.strip()))).sum()
# distinct raw status spellings (before lower-casing)
n_status_spellings = rech_raw["status"].astype(str).nunique()
# rows whose subscriber_id does not exist in subscribers
known_sids = set(subs_raw["subscriber_id"])
orphan_mask = ~rech_raw["subscriber_id"].isin(known_sids)
orphan_rech = int(orphan_mask.sum())

print(f"recharges — {len(rech_raw)} rows, {n_dup_rech} exact duplicate rows, "
      f"{n_distinct_rid} distinct recharge_id, {int(non_num_amt)} amount_inr values "
      f"that are not plain numbers, {n_status_spellings} distinct raw status spellings, "
      f"{orphan_rech} rows whose subscriber_id does not exist in subscribers.csv")

# ---------------------------------------------------------------------------
# 2. Clean subscribers
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("CLEANING subscribers")
print("=" * 60)

subs = subs_raw.copy()

# Remove exact duplicate rows
subs_before = len(subs)
subs = subs.drop_duplicates()
print(f"Removed {subs_before - len(subs)} exact duplicate rows; {len(subs)} remain")

# Standardise city: trim spaces, ignore case, map aliases
CITY_MAP = {
    "chennai": "Chennai", "madras": "Chennai",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru",
    "delhi": "Delhi", "new delhi": "Delhi",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
    "pune": "Pune",
    "kolkata": "Kolkata", "calcutta": "Kolkata",
}


def clean_city(v):
    if pd.isna(v):
        return v
    s = str(v).strip().lower()
    return CITY_MAP.get(s, s)


city_before = subs["city"].copy()
subs["city"] = subs["city"].map(clean_city)
n_city_changed = int((subs["city"] != city_before).sum())

# Map auto_renew to Yes / No
AUTO_MAP = {
    "yes": "Yes", "y": "Yes",
    "no": "No", "n": "No",
}


def clean_auto(v):
    if pd.isna(v):
        return v
    s = str(v).strip().lower()
    return AUTO_MAP.get(s, s)


auto_before = subs["auto_renew"].copy()
subs["auto_renew"] = subs["auto_renew"].map(clean_auto)
n_auto_changed = int((subs["auto_renew"] != auto_before).sum())

# Turn every age outside 10-100 into a missing value (blanks stay missing)
age_numeric = pd.to_numeric(subs["age"], errors="coerce")
blank_age_after_dedupe = int(age_numeric.isna().sum())
n_age_outside = int(((age_numeric < 10) | (age_numeric > 100)).sum())
subs["age"] = age_numeric
subs.loc[(subs["age"] < 10) | (subs["age"] > 100), "age"] = pd.NA

# City counts after cleaning
print(f"City values standardised: {n_city_changed}")
print(f"auto_renew values standardised: {n_auto_changed}")
print(f"Blank ages after duplicate removal: {blank_age_after_dedupe}")
print(f"Age values outside 10-100 set to missing: {n_age_outside}")
city_counts = subs["city"].value_counts()
print("City counts after standardisation:")
for c in ["Chennai", "Mumbai", "Bengaluru", "Delhi", "Hyderabad", "Pune", "Kolkata"]:
    print(f"  {c}: {int(city_counts.get(c, 0))}")

auto_counts = subs["auto_renew"].value_counts(dropna=False)
print(f"auto_renew counts: No={int(auto_counts.get('No', 0))}, Yes={int(auto_counts.get('Yes', 0))}, "
      f"missing={int(auto_counts.isna().sum())}")
print(f"Missing age: {int(subs['age'].isna().sum())}, missing payment_mode: {int(subs['payment_mode'].isna().sum())}")
print(f"Churned subscribers: {int(subs['churned'].sum())} "
      f"({100.0 * subs['churned'].sum() / len(subs):.2f}%)")

# ---------------------------------------------------------------------------
# 3. Clean recharges
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("CLEANING recharges")
print("=" * 60)

rech = rech_raw.copy()

# Remove exact duplicate rows
rech_before = len(rech)
rech = rech.drop_duplicates()
print(f"Removed {rech_before - len(rech)} exact duplicate rows; {len(rech)} remain")

# Remove rows whose subscriber does not exist
rech_before2 = len(rech)
rech = rech[rech["subscriber_id"].isin(known_sids)]
print(f"Removed {rech_before2 - len(rech)} orphan rows; {len(rech)} remain")

# Lower-case status
status_before = rech["status"].astype(str).str.strip()
rech["status"] = status_before.str.lower()
n_status_changed = int((rech["status"] != status_before).sum())
print(f"Status values lower-cased: {n_status_changed}")

# Convert amount_inr to numbers; rebuild text amounts from subscriber's monthly_recharge
subs_price = subs.set_index("subscriber_id")["monthly_recharge_inr"]


def clean_amount(row):
    v = str(row["amount_inr"]).strip()
    m = re.fullmatch(r"-?\d+(\.\d+)?", v)
    if m:
        return float(m.group(0))
    # text such as "INR 498" -> rebuild from that subscriber's monthly recharge
    sid = row["subscriber_id"]
    if sid in subs_price.index:
        return float(subs_price[sid])
    return pd.NA


amounts_rebuilt = 0
new_amounts = []
for _, row in rech.iterrows():
    v = str(row["amount_inr"]).strip()
    if not bool(re.fullmatch(r"-?\d+(\.\d+)?", v)):
        amounts_rebuilt += 1
    new_amounts.append(clean_amount(row))
rech["amount_inr"] = new_amounts
print(f"Amounts rebuilt from subscriber monthly_recharge_inr: {amounts_rebuilt}")

# Parse recharge_date as a date
rech["recharge_date"] = pd.to_datetime(rech["recharge_date"]).dt.date
print(f"Recharge dates parsed: {len(rech)} rows, 0 failures")

status_counts = rech["status"].value_counts()
print(f"status counts: success={int(status_counts.get('success', 0))}, "
      f"failed={int(status_counts.get('failed', 0))}, "
      f"pending={int(status_counts.get('pending', 0))}")

succ_total = rech.loc[rech["status"] == "success", "amount_inr"].sum()
print(f"Total successful recharge amount: INR {succ_total:,.0f}")

# ---------------------------------------------------------------------------
# 4. Save clean CSVs
# ---------------------------------------------------------------------------
os.makedirs(CLEAN, exist_ok=True)
subs.to_csv(os.path.join(CLEAN, "subscribers.csv"), index=False)
rech.to_csv(os.path.join(CLEAN, "recharges.csv"), index=False)
plans_raw.to_csv(os.path.join(CLEAN, "plans.csv"), index=False)
print(f"\nSaved clean tables to {CLEAN}/")

# ---------------------------------------------------------------------------
# 5. Store in SQLite
# ---------------------------------------------------------------------------
if os.path.exists(DB):
    os.remove(DB)
conn = sqlite3.connect(DB)
subs.to_sql("subscribers", conn, if_exists="replace", index=False)
rech.to_sql("recharges", conn, if_exists="replace", index=False)
plans_raw.to_sql("plans", conn, if_exists="replace", index=False)
conn.close()
print(f"Saved SQLite database to {DB}")

# ---------------------------------------------------------------------------
# 6. Run the four SQL queries
# ---------------------------------------------------------------------------
print("\n" + "=" * 60)
print("SQL QUERIES (from sql/queries.sql)")
print("=" * 60)

with open(SQL_FILE, "r") as f:
    sql_text = f.read()

# Remove comment lines (lines starting with --) from the whole text first,
# then split on semicolons. This avoids breaking on semicolons inside comments.
clean_lines = [ln for ln in sql_text.splitlines() if not ln.lstrip().startswith("--")]
clean_sql = "\n".join(clean_lines)

queries = []
for block in clean_sql.split(";"):
    block = block.strip()
    if block:
        queries.append(block)

conn = sqlite3.connect(DB)
for i, q in enumerate(queries, 1):
    print(f"\n--- Q{i} ---")
    df_q = pd.read_sql_query(q, conn)
    if i == 1:
        # Cross-check one Q1 row with a pandas groupby, as the brief asks.
        merged = rech.merge(subs[["subscriber_id", "plan_id"]], on="subscriber_id")
        merged = merged.merge(plans_raw, on="plan_id")
        prem = merged[(merged["status"] == "success") & (merged["plan_name"] == "Premium")]
        print(f"\nPandas check (Premium): total={prem['amount_inr'].sum():,.0f}, "
              f"avg={prem['amount_inr'].mean():.2f}, "
              f"subscribers={prem['subscriber_id'].nunique()}")
    elif i == 3:
        # Q3 returns every subscriber, so print a sample plus the summary the
        # README reports instead of dumping 1,000+ rows into the terminal.
        print(df_q.head(15).to_string(index=False))
        print("\nRANK() = 1 rows per city:")
        print(df_q[df_q["rnk"] == 1].groupby("city").size().to_string())
        print("\nKolkata first four rows:")
        print(df_q[df_q["city"] == "Kolkata"].head(4).to_string(index=False))
    else:
        print(df_q.to_string(index=False))
conn.close()

print("\nPart A complete.")
