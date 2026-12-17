"""Task 1: Prepare customer history (synthetic churn data).

Steps: inspect missing values, encode contract without leakage,
build a clean table and a group-based train/test split plan,
and record validation cases.
"""
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

DATA = Path("data/practice-data.csv")
OUT = Path("output")
OUT.mkdir(exist_ok=True)

REQUIRED = ["customer_id", "tenure_months", "monthly_charge",
            "tickets", "contract", "churn"]
CONTRACTS = ["Monthly", "Quarterly", "Annual"]  # fixed list, no target info used


def prepare(df):
    """Validate and encode. Missing values are never filled silently."""
    if df.empty:
        raise ValueError("empty input")
    absent = [c for c in REQUIRED if c not in df.columns]
    if absent:
        raise ValueError(f"missing columns: {absent}")
    if df[REQUIRED].isna().any().any():
        raise ValueError("missing values found")
    bad = set(df["contract"]) - set(CONTRACTS)
    if bad:
        raise ValueError(f"unknown contract: {sorted(bad)}")
    out = df.copy()
    out["customer_id"] = out["customer_id"].astype(str)
    out["contract"] = pd.Categorical(out["contract"], categories=CONTRACTS)
    return pd.get_dummies(out, columns=["contract"], prefix="contract", dtype=int)


def try_prepare(df):
    try:
        prepare(df)
        return "no error"
    except ValueError as e:
        return f"ValueError: {e}"


raw = pd.read_csv(DATA)

# 1. Missing value report
raw.isna().sum().to_csv(OUT / "missing_report.csv", header=["missing_count"])

# 2. Clean table (contract one-hot encoded with a fixed category list)
clean = prepare(raw)

# 3. Split plan: split by customer_id so no customer is in both sets
gss = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
train_idx, test_idx = next(gss.split(clean, groups=clean["customer_id"]))
clean["split"] = "train"
clean.loc[test_idx, "split"] = "test"
clean.to_csv(OUT / "clean_table.csv", index=False)
plan = clean.groupby(["customer_id", "split"]).size().reset_index(name="rows")
plan.to_csv(OUT / "split_plan.csv", index=False)

# 4. Validation cases (expected vs observed, computed from real runs)
dummy_cols = [c for c in clean.columns if c.startswith("contract_")]
t1 = (f"rows={len(clean)}, missing={int(clean.isna().sum().sum())}, "
      f"contract columns={dummy_cols}")
t1_ok = len(clean) == 160 and clean.isna().sum().sum() == 0 and len(dummy_cols) == 3

t2 = try_prepare(raw.iloc[0:0])
t3_df = raw.copy()
t3_df.loc[0, "contract"] = "Weekly"
t3 = try_prepare(t3_df)

train_ids = set(clean.loc[clean.split == "train", "customer_id"])
test_ids = set(clean.loc[clean.split == "test", "customer_id"])
t4 = f"shared customers between train and test={len(train_ids & test_ids)}"

results = pd.DataFrame([
    ["T01", "Normal input", "160 rows, 0 missing, 3 contract columns", t1,
     "PASS" if t1_ok else "FAIL", "output/clean_table.csv"],
    ["T02", "Missing or empty input", "ValueError: empty input", t2,
     "PASS" if t2.startswith("ValueError: empty") else "FAIL",
     "console output of prepare.py"],
    ["T03", "Constraint violation (unknown contract 'Weekly')",
     "ValueError: unknown contract", t3,
     "PASS" if "unknown contract" in t3 else "FAIL",
     "console output of prepare.py"],
    ["T04", "Leakage check on split", "shared customers=0", t4,
     "PASS" if not (train_ids & test_ids) else "FAIL",
     "output/split_plan.csv"],
], columns=["test_id", "test_case", "expected", "observed", "pass_fail", "evidence"])
results.to_csv(OUT / "validation_results.csv", index=False)

print(results.to_string(index=False))
print("\nTrain customers:", sorted(train_ids))
print("Test customers:", sorted(test_ids))