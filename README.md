# SWYNEX Task 1: Prepare customer history

Simulated customer churn project. All data is **synthetic** (fictional practice case).

## Files
- `data/practice-data.csv` - original input (160 rows, 6 fields, unchanged)
- `data/data-dictionary.csv` - field descriptions
- `prepare.py` - cleaning, encoding, split plan and validation
- `output/clean_table.csv` - clean table (contract one-hot encoded + `split` column)
- `output/split_plan.csv` - which customer goes to train or test
- `output/missing_report.csv` - missing value count per column
- `output/validation_results.csv` - 4 validation cases (expected, observed, evidence)
- `output/test_log.txt` - console log of the run

## Tools
Python 3.14, pandas, scikit-learn

## How to reproduce
1. `pip install pandas scikit-learn`
2. Put `practice-data.csv` in `data/`
3. Run `python prepare.py`

## Workflow (original to output)
1. Read `practice-data.csv` and count missing values per column (none found; nothing was filled or replaced).
2. Validate columns, empty input and allowed contract values.
3. Encode `contract` (Monthly, Quarterly, Annual) as one-hot columns using a fixed category list. The encoding does not use `churn` or any test data, so there is no leakage.
4. Build the split plan with `GroupShuffleSplit` (test size 25%, random_state=42), grouped by `customer_id`.
5. Run validation cases and save results.

## Findings and assumptions
- 160 rows but only 8 unique `customer_id` values (20 rows each), so rows are customer history records.
- No missing values in any column.
- `customer_id` is kept as text. Units of other fields are fictional practice values.
- Split is by customer, so no customer appears in both train and test.
- Train customers: 001, 003, 004, 005, 007, 008. Test customers: 002, 006.
- Missing values or unknown contract types raise an error instead of being silently replaced.

## Validation
See `output/validation_results.csv`: T01 normal input, T02 empty input, T03 unknown contract value, T04 leakage check. All 4 passed in the observed run.

## Limitations
- Only 8 customers, so the test set (2 customers) is very small and churn balance is not guaranteed.
- No imputation strategy was needed because the data has no missing values.
- Synthetic data only; results do not represent real customers.