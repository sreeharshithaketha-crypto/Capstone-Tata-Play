# Tata Play Subscriber Retention & Support Copilot — Capstone Project

## Overview

This is my capstone project for the Tata Play Subscriber Retention & Support Copilot. I built it as one Python repository in four parts. The data is synthetic and fictional; the Tata Play name is only the business frame for the exercise. All language-model calls use the supplied offline `mock_llm.py`, so no external LLM API key or account is required. Part D uses `all-MiniLM-L6-v2`, which may need to be downloaded once before it can be reused from the local cache.

**Part A — Data Foundation.** The raw subscriber and recharge exports contain duplicates, inconsistent city spellings, impossible ages and text where numbers belong. I audited the raw files, cleaned them with pandas, saved three clean tables, loaded them into SQLite and wrote four SQL queries (including two window-function queries).

**Part B — Churn Prediction.** I built a model that predicts which subscribers will cancel in April 2026. I excluded two leakage columns, split the data before fitting any preprocessing, chose the alert threshold by what mistakes cost, and evaluated the test set once.

**Part C — Segments and Revenue at Risk.** I clustered subscribers with K-means, built a next-cycle spend model with Linear/Ridge/Lasso regression, and ranked the 15 test subscribers whose revenue is most at risk.

**Part D — Support Copilot.** I built an offline LLM pipeline that classifies support tickets, extracts structured ticket records with Pydantic validation and retry, answers policy questions with retrieval over ChromaDB, and writes validated retention briefs for the Part C priority list.

The four parts connect: Part A produces the clean tables and database; Part B consumes them and saves the churn model and test scores; Part C consumes the clean subscribers and Part B's test scores; Part D reads the database, the saved churn model, the segment file and the priority list.

## Reproduce

Run these commands in order from a clean clone. I used Python 3.12.10 on Windows. The same commands work on macOS/Linux with the `source` activation line.

```bash
# 1. Create the virtual environment
python -m venv .venv

# 2. Activate it
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# Windows cmd:
# .venv\Scripts\activate.bat
# macOS/Linux:
# source .venv/bin/activate

# 3. Install the allowed libraries
python -m pip install --upgrade pip
python -m pip install -r requirements.txt

# 4. Generate the raw synthetic data (run once)
python generate_data.py
# Expected last line:
#   generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5

# 5. Part A — audit, clean, store and query
python src/part_a.py

# 6. Part B — churn model and test scores
python src/part_b.py

# 7. Part C — segments, spend model and revenue at risk
python src/part_c.py

# 8. Part D — classifier, extraction, policy assistant and retention briefs
python src/part_d.py

# 9. Prove the copilot retry path (optional, but it is the evidence in Part D)
python tests/test_copilot_retry.py
```

`generate_data.py` writes `data/raw/` and `data/policies/`. Those two folders are generated, so they are not committed; step 4 recreates them. The committed artefacts are `data/clean/*.csv`, `data/tataplay.db` and the files in `outputs/`.

Library versions used for the committed results: Python 3.12.10, pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.9.0, chromadb 1.5.9, sentence-transformers 6.3.0 and requests 2.34.2. `sentence-transformers` installed torch 2.15.0 as a dependency. The brief's reference run used numpy 2.4.6 and langchain-core 1.8.4; the brief allows newer versions if the README says which were used, and all counts, sums and mock outputs below match the references exactly. Estimator values are within the stated tolerances.

## Part A

### Data Foundation: Audit, Clean, Store, Query

#### Raw audit

`subscribers.csv` has shape (2,415, 17). The dtype and missing-value table below is what pandas reported on the raw file. `str` is pandas' string dtype.

| Column | dtype | Missing | Missing % |
|---|---|---|---|
| subscriber_id | str | 0 | 0.0% |
| city | str | 0 | 0.0% |
| plan_id | str | 0 | 0.0% |
| tenure_months | int64 | 0 | 0.0% |
| age | float64 | 99 | 4.1% |
| payment_mode | str | 116 | 4.8% |
| auto_renew | str | 0 | 0.0% |
| add_on_count | int64 | 0 | 0.0% |
| monthly_recharge_inr | int64 | 0 | 0.0% |
| hours_watched_per_week | float64 | 0 | 0.0% |
| hd_hours_per_week | float64 | 0 | 0.0% |
| sports_hours_per_week | float64 | 0 | 0.0% |
| channels_watched | int64 | 0 | 0.0% |
| support_calls_90d | int64 | 0 | 0.0% |
| closure_request_logged | str | 0 | 0.0% |
| next_cycle_recharge_inr | float64 | 516 | 21.4% |
| churned | int64 | 0 | 0.0% |

`recharges.csv` has shape (13,055, 6). Every raw column is text at this stage, including `amount_inr` and `recharge_date`.

| Column | dtype | Missing | Missing % |
|---|---|---|---|
| recharge_id | str | 0 | 0.0% |
| subscriber_id | str | 0 | 0.0% |
| recharge_date | str | 0 | 0.0% |
| amount_inr | str | 0 | 0.0% |
| status | str | 0 | 0.0% |
| channel | str | 0 | 0.0% |

The specific audit figures match the brief exactly:

- **Subscribers:** 2,415 rows, 15 exact duplicate rows, 2,400 distinct `subscriber_id`, 99 blank `age`, 6 `age` values outside 10–100, 116 blank `payment_mode`, 22 distinct raw city spellings, 6 distinct raw `auto_renew` spellings, 516 blank `next_cycle_recharge_inr`.
- **Recharges:** 13,055 rows, 60 exact duplicate rows, 12,995 distinct `recharge_id`, 366 `amount_inr` values that are not plain numbers, 6 distinct raw `status` spellings, 10 rows whose `subscriber_id` does not exist in `subscribers.csv`.

#### Cleaning rules and counts

I did **not** fill any missing value in Part A. Imputation belongs inside the Part B pipeline after the train/validation/test split, so no test row can influence the imputer or scaler.

**Subscribers:**

- Removed 15 exact duplicate rows, leaving 2,400 rows.
- Standardised `city` to exactly seven cities by trimming spaces, ignoring case and mapping the aliases (Bangalore → Bengaluru, Bombay → Mumbai, Madras → Chennai, Calcutta → Kolkata, New Delhi → Delhi, Hyd → Hyderabad). This changed **892** values on the 2,400 deduplicated rows.
- Mapped `auto_renew` to Yes / No. This changed **695** values. The final counts are No 1,355 / Yes 1,045, with 0 missing.
- Turned every `age` outside 10–100 into a missing value. The raw file had 99 blanks and 6 impossible ages. After duplicate removal, 98 blanks remained (one blank was in a duplicate row) and all 6 impossible ages remained, so the final missing count is **104**.
- `payment_mode` had 116 raw blanks; after duplicate removal **114** remained. They were not filled.
- The cleaned table has **514 churned subscribers (21.42%)**.

The final city counts are Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245 and Kolkata 156.

**Recharges:**

- Removed 60 exact duplicate rows, leaving 12,995 rows.
- Removed 10 rows whose subscriber was not in the subscriber table, leaving **12,985** rows.
- Lower-cased `status`, which changed **5,099** values and reduced 6 raw spellings to three statuses.
- Converted `amount_inr` to numbers. The raw file had **366** values that were not plain numbers (for example `INR 498`). Two of those rows were removed by the duplicate/orphan steps, so **364** values were rebuilt from each subscriber's `monthly_recharge_inr`.
- Parsed `recharge_date` as a date: **12,985 rows, 0 failures**.
- Final status counts: success 11,442, failed 1,422, pending 121.
- Total successful recharge amount: **INR 6,457,573**.

#### Clean outputs

- `data/clean/subscribers.csv` — 2,400 rows.
- `data/clean/recharges.csv` — 12,985 rows.
- `data/clean/plans.csv` — 6 rows, copied unchanged.
- `data/tataplay.db` — SQLite database with tables `subscribers`, `recharges` and `plans`.

I kept the clean tables as CSVs for inspection and also loaded them into one local SQLite file. SQLite needs no server; it lets Part A run window-function SQL, and it gives Part B and Part D one consistent database for recharge history while still allowing Part C to read the clean subscriber CSV.

#### SQL query results

The four queries are in `sql/queries.sql`. Q1 uses only successful recharges.

**Q1 — revenue by plan:**

| plan_name | total_revenue | avg_revenue | subscriber_count |
|---|---:|---:|---:|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

I confirmed one row with a pandas groupby: Premium total 1,471,199, average 860.35, 339 distinct subscribers. It matches the SQL result.

**Q2 — subscribers who never successfully recharged:** **76** subscribers, of whom **68** have `tenure_months = 0`. An INNER JOIN would silently hide these 76 because an INNER JOIN keeps only rows with a matching successful recharge; these subscribers have no such row, so they would disappear. The LEFT JOIN plus `WHERE r.recharge_id IS NULL` keeps them.

**Q3 — ranking within a city:** I totalled successful recharge amounts per subscriber and put RANK(), DENSE_RANK() and ROW_NUMBER() side by side, partitioned by city and ordered by total descending.

| City | Subscribers with RANK() = 1 |
|---|---:|
| Bengaluru | 10 |
| Chennai | 10 |
| Delhi | 5 |
| Hyderabad | 5 |
| Kolkata | 2 |
| Mumbai | 6 |
| Pune | 4 |

`ROW_NUMBER() = 1` is always exactly one row per city because it breaks ties by `subscriber_id`.

Kolkata's first four rows:

| subscriber_id | total_amount | RANK | DENSE_RANK | ROW_NUMBER |
|---|---:|---:|---:|---:|
| TP00074 | 6,876 | 1 | 1 | 1 |
| TP00917 | 6,876 | 1 | 1 | 2 |
| TP00143 | 6,582 | 3 | 2 | 3 |
| TP01355 | 6,582 | 3 | 2 | 4 |

For "the top spender per city" I would use **ROW_NUMBER()**, because the request is one row per city and ROW_NUMBER gives exactly that. RANK() and DENSE_RANK() both keep ties at rank 1, so Bengaluru returns 10 rows and Mumbai returns 6; that is not one top spender per city. The two functions differ only after a tie: RANK leaves a gap (1, 1, 3) while DENSE_RANK does not (1, 1, 2), and neither breaks the tie. If the business wanted *all* tied top spenders, RANK() would be the right choice instead.

**Q4 — running total for TP00010:** 5 successful recharges, running total ends at **2,490**.

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---:|---:|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

## Part B

### Churn Prediction You Can Trust

#### Problem framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers the retention desk should contact before they cancel in April 2026 |
| Who acts, and what do they do differently? | The retention desk offers a targeted deal to high-risk subscribers and leaves low-risk subscribers alone, instead of treating every subscriber the same |
| Exact target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Is the target a number, a category or absent? | A binary category; it is present for every training row |
| What does a wrong prediction cost? | Missing a churner costs INR 1,200 in lost revenue; offering a deal to a subscriber who would have stayed costs INR 300 |

Class balance: **514 of 2,400 subscribers churned (21.42%)**.

#### Modelling table and leakage

I joined three recharge features to each subscriber, computed from the clean recharges in the six-month window **2025-10-01 to 2026-03-31** (the SQL lower bound is written literally as `2025-10-01`, matching `date('2026-03-31', '-6 months')`; no recharge rows exist before 2025-10-01, so results are identical):

- `n_success_6m` — number of successful recharges in the window.
- `n_failed_6m` — number of failed recharges in the window.
- `recency_days` — days from 2026-03-31 to the last successful recharge, missing when there is none.

Subscribers with no recharge rows get 0 for both counts; `recency_days` is missing for **76** subscribers. The modelling table has 2,400 rows and 16 features: 12 numeric and 4 categorical (`city`, `plan_id`, `payment_mode`, `auto_renew`).

I excluded two columns from every final model:

- `closure_request_logged` — recorded when a subscriber asks to close the account, which is effectively the outcome.
- `next_cycle_recharge_inr` — recorded after the April decision, so it is not known at prediction time.

Keeping either one would make the model look accurate for the wrong reason.

#### Split and preprocessing

I split the test set first (20%), then split the remaining 80% into training and validation (25% of the remainder for validation). That gives a 60/20/20 split:

| Set | Rows | Churners |
|---|---:|---:|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Training rows fit the models and the preprocessing. Validation rows choose the model and the alert threshold. The test set is transformed once with the already-fitted preprocessing and evaluated once at the end. No imputer, scaler, encoder or threshold search saw a test row.

The preprocessing is one `ColumnTransformer`:

- Numeric columns: `SimpleImputer(strategy="median")` then `StandardScaler`.
- Categorical columns: `SimpleImputer(strategy="most_frequent")` then `OneHotEncoder(handle_unknown="ignore")`.

It produces **31** output columns. The learned median age is **38.0**. The scaler's mean tenure is **22.65** on the 1,440 training rows, while the mean over all 2,400 rows is **22.46**; the small difference is expected because the scaler only saw the training sample. There are 0 missing values after the transform on train, validation and test.

#### Leakage experiment

I trained the same RandomForest twice on the validation set, once with the two leakage columns added and once without them:

| Configuration | Accuracy | Churn F1 |
|---|---:|---:|
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

The leaked version looks excellent, but it is fake: `closure_request_logged` and `next_cycle_recharge_inr` are only known once the subscriber has effectively decided to leave. The honest model is the one without them.

#### Baseline and simple models

All rows below are validation-set results.

| Model | Accuracy | Precision | Recall | F1 (churn) | Train accuracy |
|---|---:|---:|---:|---:|---:|
| Majority class (always "stays") | 0.785 | — | — | 0.000 | — |
| LogisticRegression (max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 | — |
| DecisionTree (unrestricted) | — | — | — | 0.459 | 1.000 |
| RandomForest (default) | — | — | — | 0.514 | 1.000 |

The unrestricted tree and the default forest both reach 100% training accuracy but much lower validation F1. They memorise the training rows instead of learning patterns that generalise.

#### Decision-tree depth sweep

| Depth | Train accuracy | Validation churn F1 |
|---:|---:|---:|
| 1 | 0.815 | 0.434 |
| 2 | 0.832 | 0.413 |
| 3 | 0.839 | 0.408 |
| 4 | 0.844 | 0.422 |
| 5 | 0.863 | 0.529 |
| 6 | 0.883 | 0.545 |
| 7 | 0.908 | 0.488 |
| 8 | 0.924 | 0.489 |
| 9 | 0.944 | 0.468 |
| 10 | 0.957 | 0.440 |

Training accuracy rises all the way to 0.957, but validation F1 peaks at depth 6 and then falls. That widening gap is what overfitting looks like: deeper trees keep carving out rules that only fit the training rows.

#### Cross-validation tuning

I used `StratifiedKFold(n_splits=5, shuffle=True, random_state=42)` and `GridSearchCV(..., scoring="f1")` on the training rows only.

| Model | Combinations | Fits | Best parameters | Best mean CV F1 | Std |
|---|---:|---:|---|---:|---:|
| LogisticRegression | 5 | 25 | C=100 | 0.507 | 0.035 |
| RandomForest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Logistic regression is more consistent across folds: its F1 standard deviation is 0.035 against 0.061 for the forest. That matters because the retention desk needs a stable ranking and a stable threshold each time the model is retrained; a model whose fold-to-fold score moves more is harder to trust operationally.

#### Choosing the alert threshold by cost

For each tuned model I took `predict_proba` on the validation set and tried every threshold from 0.10 to 0.90 in steps of 0.05. The cost of a threshold is 1,200 × missed churners + 300 × needless offers.

| Model | Best threshold | Missed churners | Needless offers | Validation cost |
|---|---:|---:|---:|---:|
| LogisticRegression | 0.20 | 19 | 112 | INR 56,400 |
| RandomForest | 0.30 | 27 | 69 | INR 53,100 |

I selected the RandomForest because it had the lower validation cost. The threshold is not the default 0.5 and was not chosen on the test set.

I compared a linear model and a tree ensemble because they make different assumptions: logistic regression fits a linear decision boundary on transformed inputs, while a random forest can capture nonlinearities and interactions. Both were tuned on the same folds and scored with the same cost formula, so the choice was not a guess. On the confusion matrix, a false negative is a churner the retention desk would not contact; a false positive is a subscriber who would have stayed but receives an unnecessary offer. That is why the costs are 1,200 versus 300 and why F1 alone is not the selection rule.

#### Test-set evaluation

Both models were evaluated once on the test set with the thresholds chosen on validation.

**LogisticRegression @ 0.20:** TN=275, FP=102, FN=17, TP=86; precision 0.457, recall 0.835, F1 0.591, cost **INR 51,000**.

**RandomForest @ 0.30:** TN=310, FP=67, FN=29, TP=74; precision 0.525, recall 0.718, F1 0.607, cost **INR 54,900**.

The two reference policies are: doing nothing costs **INR 123,600** (103 churners × 1,200), and offering everybody costs **INR 113,100** (377 stayers × 300). The selected RandomForest's test cost is **44.4%** of the no-action cost. The three required bars pass: cost ≤ 60% of no-action (INR 74,160), recall ≥ 0.55 (0.718) and F1 ≥ 0.50 (0.607).

One honest note: the logistic regression happened to have a lower test cost (51,000) than the RandomForest (54,900). I still kept the RandomForest because it was selected on validation cost. Switching models after looking at the test result would make the test set part of model selection, which is exactly the leakage this part is trying to avoid. The test comparison is reported for both models, but the choice was made before the test set was touched.

#### What drives churn

The RandomForest's five most important features:

| Feature | Importance |
|---|---:|
| support_calls_90d | 0.1961 |
| recency_days | 0.0906 |
| tenure_months | 0.0818 |
| n_success_6m | 0.0786 |
| hd_hours_per_week | 0.0668 |

The tuned logistic regression's numeric coefficients are:

| Feature | Coefficient |
|---|---:|
| support_calls_90d | +1.075 |
| tenure_months | −0.511 |
| n_failed_6m | +0.211 |

Support calls are the strongest signal in both models: more calls go with higher churn risk. Longer tenure goes with lower risk, and more failed recharges go with higher risk. The largest logistic coefficient overall was `auto_renew_Yes` at −1.324, meaning subscribers already on auto-renew are less likely to churn. These coefficients are on standardised numeric columns and one-hot categorical columns, so their magnitudes are not directly comparable across different kinds of feature; the signs and the forest importances are the safer reading.

#### Saved artefacts

I saved the full selected pipeline (preprocessing plus model) to `outputs/churn_model.joblib` and reloaded it to confirm it reproduces the test probabilities exactly. `outputs/test_scores.csv` has 480 rows with columns `subscriber_id`, `churn_probability` and `churned`.

## Part C

### Segments, Spend Model and Revenue at Risk

#### K-means clustering

I standardised `tenure_months`, `hours_watched_per_week` and `monthly_recharge_inr` with `StandardScaler`, then fitted `KMeans(n_clusters=K, n_init=10, random_state=42)` for every K from 2 to 8.

| K | Inertia | Silhouette |
|---:|---:|---:|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

K=8 always has lower inertia than K=2 because more clusters can always fit the training data more closely; lower inertia is not automatically better. K=2 has the best silhouette here because two broad groups are well separated, but two groups are too coarse for a retention team that needs different actions. Neither number alone picks K. I chose **K=4** from the allowed {3, 4, 5}: the inertia drop from K=3 to K=4 (2,813.0 → 2,193.9) is the elbow, the silhouette is a reasonable 0.340, and four segments are easy to explain to the business.

#### Segment profiles and actions

| Segment | Size | Mean tenure (months) | Mean hours/week | Mean monthly recharge | Churn rate | Name | Recommended action |
|---:|---:|---:|---:|---:|---:|---|---|
| 0 | 593 | 23.6 | 7.1 | INR 301 | 22.4% | Low-Engagement | Low-cost re-engagement such as content tips or SMS; no expensive discount |
| 1 | 543 | 34.2 | 22.2 | INR 560 | 13.4% | Regular | Offer a longer pack or an add-on bundle to lock in the habit |
| 2 | 480 | 34.2 | 33.6 | INR 942 | 10.6% | Premium | Proactive premium care; hold the discount until risk rises |
| 3 | 784 | 6.3 | 14.9 | INR 514 | 32.8% | At-Risk | Onboarding and auto-renew setup call, plus support follow-up |

Segment 2 is **Premium** because it has the highest mean monthly recharge (INR 942). Segment 3 is **At-Risk** because it has the highest churn rate (32.8%) and the newest subscribers (mean tenure 6.3 months). Cluster numbers are only labels; they have no order and could be renumbered on another run.

#### New subscriber assignment

I assigned a new subscriber with tenure 4 months, 15 hours/week and INR 520 monthly recharge by hand. After scaling with the fitted scaler, the point was `[-1.2063, -0.3226, -0.1429]`. The Euclidean distances to the centroids were:

| Segment | Distance |
|---|---:|
| 3 (At-Risk) | 0.1529 |
| 0 (Low-Engagement) | 1.7083 |
| 1 (Regular) | 2.0937 |
| 2 (Premium) | 3.1170 |

The nearest centroid is At-Risk at 0.1529, and `kmeans.predict` agrees. The check is that the hand calculation and `predict` match; the cluster number itself has no meaning.

#### Collinearity

| | hours | HD | sports | channels |
|---|---:|---:|---:|---:|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

The pairs above |0.9| are hours–HD 0.979, hours–sports 0.947, hours–channels 0.938, HD–sports 0.927 and HD–channels 0.921. Sports–channels is 0.891, just below the line. These features move together: a subscriber who watches a lot tends to watch more HD, more sports and more channels. That makes individual regression coefficients unstable, which is why the regularised models and the stability experiment matter.

#### Spend model

I used only the 1,886 subscribers who stayed (`churned = 0`) and predicted `next_cycle_recharge_inr` from seven features: `monthly_recharge_inr`, `tenure_months`, `hours_watched_per_week`, `hd_hours_per_week`, `sports_hours_per_week`, `channels_watched` and `support_calls_90d`. The split was `train_test_split(test_size=0.2, random_state=42)`, giving **1,508 training rows and 378 test rows**. Each pipeline is `StandardScaler` followed by the model; Ridge and Lasso chose alpha with `GridSearchCV(cv=5, scoring="r2")` over `{0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100}` on the training rows only.

| Model | Best alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---:|---:|---:|---:|---:|
| LinearRegression | — | — | 0.9930 | 20.16 | 24.70 |
| Ridge | 0.01 | 0.9941 | 0.9930 | 20.16 | 24.70 |
| Lasso | 0.1 | 0.9941 | 0.9930 | 20.11 | 24.65 |

All three models predict next-cycle recharge very well on this data. The Lasso is slightly better on MAE and RMSE (20.11 / 24.65) and Ridge's best alpha is 0.01.

I have to be honest about that R²: the synthetic `next_cycle_recharge_inr` is generated from a near-deterministic function of the subscriber's monthly recharge, HD hours and sports hours, so a 0.993 test R² is much easier here than it would be on real spend data. It shows the pipeline works, not that real-world spend is this predictable.

#### Lasso and stability

Lasso's coefficients on standardised data are exactly zero for `tenure_months`, `hours_watched_per_week` and `channels_watched`. These features are correlated with `monthly_recharge_inr` and with each other. The L1 penalty can keep one representative feature and zero out a redundant one; it does not mean those features are useless to the business, only that they add no unique linear information once the others are present.

For the stability experiment I refit a `StandardScaler + LinearRegression` pipeline and a `StandardScaler + Ridge(alpha=30)` pipeline on five random 80% subsamples of the training rows (`random_state = 0` to `4`) and looked at the coefficient of `hours_watched_per_week`:

| Model | Population std of the coefficient (ddof=0) |
|---|---:|
| LinearRegression | 1.9451 |
| Ridge (alpha=30) | 0.8955 |

Ridge is about half as variable as plain linear regression. The individual linear coefficients ranged from −7.7364 to −1.7122 across the five subsamples, while the Ridge coefficients stayed around 13.0–15.6. With correlated features, a single coefficient is not a reliable measure of that feature's effect; regularisation makes the fitted model more stable, which is why Ridge is the safer choice here.

#### Revenue at risk

For every one of the 480 test subscribers, including those who left, I predicted next-cycle recharge with the best Ridge pipeline and computed:

`revenue_at_risk_inr = churn_probability × predicted_next_recharge_inr`

The 15 highest values are in `outputs/retention_priority.csv`. Their total revenue at risk is **INR 8,716.53**, and **12 of the 15 actually churned**. The brief's bar is at least 9 of 15, so this passes; the base rate in the test set is 21%. The top five are:

| subscriber_id | churn_probability | predicted_next_recharge_inr | revenue_at_risk_inr | segment_name | churned |
|---|---:|---:|---:|---|---:|
| TP00798 | 0.82 | 973.55 | 796.00 | Premium | 1 |
| TP02346 | 0.73 | 1,012.06 | 735.79 | Premium | 1 |
| TP02228 | 0.58 | 1,194.10 | 695.89 | Premium | 1 |
| TP00923 | 0.53 | 1,298.76 | 690.81 | Premium | 1 |
| TP00986 | 0.70 | 908.66 | 640.20 | At-Risk | 1 |

This list is built from test-set subscribers whose outcome is already known, so it illustrates the method and is not a forward-looking evaluation.

## Part D

### Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

#### Task 1 — reliable LLM client

`src/llm_client.py` provides `call_llm(messages, temperature=0.0, max_tokens=300)`. It builds the `Authorization: Bearer …` and `Content-Type: application/json` headers and the payload with model `openai/gpt-4o-mini`. By default it calls `mock_llm.post(mock_llm.URL, headers=…, json=…)` and returns the assistant text only on HTTP 200. It retries only on 429, at most three times, waiting `0.05 × 2**n` seconds before retry n = 0, 1, 2. For 400, 401 and 404 it raises a clear error without retrying. It prints a note when `finish_reason` is `"length"`. Every function has a docstring.

There is a live-mode switch: setting the environment variable `LLM_MODE=live` makes the same function use `requests.post` against the real endpoint in `mock_llm.URL`, with the key read from `LLM_API_KEY`. No key is hard-coded and no live call was made during this project; the switch exists so a real endpoint can be reached by configuration alone.

The demonstrations, each after `mock_llm.reset()`:

| # | Test | Result |
|---|---|---|
| a1 | Request with no Authorization header | HTTP 401, as expected |
| a2 | Request to a wrong URL | HTTP 404, as expected |
| b | Request with `max_tokens=3` | `finish_reason = "length"` |
| c1 | "What is my name?" with no earlier turn | "I do not know your name." |
| c2 | Same question after "My name is Asha." plus an assistant reply | "Your name is Asha." |
| d | 30 simple calls in a loop | 3 rate-limited responses recovered, 33 calls to `post` in total |

#### Task 2 — ticket classification

I built the classifier with `ChatPromptTemplate.from_messages` and `prompt | my_function | StrOutputParser()`, where `my_function` converts the prompt value with `.to_messages()`, calls `call_llm` and returns the text. I dropped the four unreadable `...` tickets, leaving 146 readable tickets, and reset the mock before each of the three runs.

| Prompt | Valid labels | Correct | Accuracy | Rate limits recovered |
|---|---:|---:|---:|---:|
| Weak ("TICKET CLASSIFIER. Classify the ticket.") | 0 / 146 | 0 | 0.00% | 18 |
| Strong zero-shot | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot (13 labelled examples) | 146 / 146 | 142 | 97.26% | 18 |

The weak prompt does not produce usable labels at all. The strong zero-shot prompt is good, and the few-shot prompt is best because the examples show the exact label format and the boundary between similar intents.

The four tickets few-shot still gets wrong are:

| Ticket | True category | Predicted |
|---|---|---|
| T0041 | plan_change | billing |
| T0094 | cancellation | signal |
| T0110 | signal | cancellation |
| T0136 | signal | cancellation |

T0041 says the last recharge went through fine and then asks to move to Premium; T0094 says "cancel" and "picture keeps freezing"; T0110 and T0136 say "I do not want to cancel" but mention a signal problem. Each one mentions two intents, so a single-label classifier has to choose one and sometimes chooses the wrong one. I would fix this with hierarchical or multi-label classification, or by adding a `mixed` label and a second pass that extracts both intents. Chain-of-thought prompting would be worth its extra token cost for complex multi-step reasoning where the path to the answer matters; it is not needed here because these labels are short, keyword-discernible single-intent decisions.

`outputs/ticket_classification.csv` has columns `ticket_id`, `true_category`, `zero_shot` and `few_shot`.

#### Task 3 — validated structured extraction with retry

The Pydantic model `TicketRecord` has `subscriber_id` (optional string), `category` (a `Literal` of billing, signal, plan_change, cancellation, other), `urgency` (`Field(ge=1, le=5)`) and `wants_refund` (boolean). The three hand-made demonstrations behaved as required:

1. `urgency="3"` was converted to the integer 3.
2. `urgency=9` raised `ValidationError` with field `urgency` and error type `less_than_equal`.
3. `category="refund"` raised `ValidationError` with field `category` and error type `literal_error`.

The extraction chain is a system message starting with `TICKET EXTRACTOR` and embedding `parser.get_format_instructions()` through the prompt's `partial` method, a human message that is exactly the ticket text, my `call_llm` function, and `PydanticOutputParser(pydantic_object=TicketRecord)`. On a parse failure I retry up to two times, each time appending the model's bad reply as an assistant message and a user message starting with `VALIDATION ERROR:` followed by the error text. A ticket that still fails is recorded as `manual_review` and does not crash the run.

I processed all 150 tickets in file order after `mock_llm.reset()`:

- **118** valid on the first attempt.
- **28** valid after one retry.
- **4** manual_review (the four `...` unreadable tickets).
- **32** first-attempt failures: 12 not-valid-JSON replies (chatty prose), 4 unreadable tickets, and 16 valid-JSON replies that broke the schema. Of the 16 schema failures, **6** had `urgency=7` and **10** had a category outside the allowed list.
- **23** rate-limited responses recovered.
- Among the 146 valid records, **31** have `wants_refund = true` and **75** have a null `subscriber_id`.

In production, `manual_review` tickets would go to a human agent rather than being dropped or guessed.

`outputs/ticket_extractions.jsonl` has one line per ticket with `ticket_id`, `status`, `attempts` and `record` (the serialised record, or null for manual_review).

#### Task 4 — retrieval-augmented policy assistant

**Chunking.** `chunk_text(text, size=400, overlap=60)` starts chunks at positions 0, 340, 680, … and uses a start only while `start + overlap < len(text)`. The five policy files produced **13** chunks: cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2. The 200/30 version produced **25** chunks: cancellation 4, plan change 5, recharge and refund 6, retention offers 5, technical support 5.

**Storage.** I used an in-memory `chromadb.Client()`, a collection with cosine distance (`metadata={"hnsw:space": "cosine"}`) and `embedding_functions.SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`. Similarity is reported as `1 − distance`. Chunk ids are unique and each metadata entry has `source` and `chunk`.

**Retrieval evaluation.** On the 12 answerable questions:

- Correct file in top-3: **12 / 12**.
- Correct file in top-1: **12 / 12**.
- Expected fact in the top-3 chunks: **12 / 12**.
- Top-1 similarity range for answerable questions: **0.334 – 0.637**.
- Top-1 similarity range for unanswerable questions: **−0.047 – 0.304**.
- Keyword baseline top-1 accuracy: **9 / 12**.

The keyword baseline is the required lower-case word-overlap rule: count the words each policy file shares with the question, subtract `mock_llm.STOP`, and pick the file with the most shared words, with ties to the alphabetically first file. Meaning-based search beats it because the questions use different words from the policy text; for example, a question about a failed top-up and a refund does not need to repeat the exact policy wording for the embedding to find the refund section. The embedding model maps paraphrases such as "top-up" and "recharge" to nearby vectors, while the keyword baseline only counts exact word overlaps and misses those paraphrases.

**Rejection threshold.** The midpoint between the highest unanswerable similarity (0.304) and the lowest answerable similarity (0.334) is **0.319**. Questions below it get exactly `I don't have enough information to answer that.` without calling the model. The margin is thin - the window between the two ranges is only about 0.03 wide - so a different embedding build could move a borderline question. I would rather state that than pretend the threshold is robust. This threshold is calibrated on the same 16-question evaluation set used for reporting; the 4/4 fallback result is not an independent test of generalisation.

The unanswerable question closest to being mistaken for answerable is **"Is international roaming available on the mobile app?"** at similarity 0.304, just below the 0.319 threshold. It shares the token "app" with the technical-support and cancellation text (for example "app issues" and "through the app"), which lifts its similarity above the other unanswerable questions, but none of the policy files mentions international roaming.

**Grounded versus ungrounded.** With the grounded prompt, **12 / 12** answerable answers contain the expected fact and **4 / 4** unanswerable questions get the exact fallback sentence. With the ungrounded prompt, all 16 questions receive the same confident invented answer: "As of my last update, this is usually processed within 3 working days and the fee is typically INR 500." That is the point of the grounding check.

**Chunk-size comparison.** Rebuilding the collection at 200/30 gives 25 chunks. The correct *file* is still retrieved in the top 3 for 12/12 questions, but the expected *fact* is in the top-3 chunks for only **11 / 12**, and only **8 / 12** grounded answers contain it (the 400/60 build gets 12/12 and 12/12). Smaller chunks lose information because a 200-character window can cut a policy sentence in half: the retrieved chunk may mention the topic without the condition or the answer that makes it useful. The mock sometimes returns a fragment when a chunk boundary cuts a sentence, so I checked whether the expected fact was present rather than expecting a clean sentence.

`outputs/rag_eval.csv` has columns `question`, `expected_file`, `top1_source`, `top1_similarity`, `hit_at_3`, `grounded_answer` and `ungrounded_answer`.

#### Task 5 — retention copilot

`src/copilot.py` provides `build_brief(subscriber_id, collection=...)`. For each of the 15 subscribers in `outputs/retention_priority.csv` it:

1. Reads `tenure_months` and the number of failed recharges from the Part A SQLite database. The SQL uses the same six-month window as `features.py` (2025-10-01 to 2026-03-31), and a SQL NULL sum becomes 0.
2. Rebuilds the subscriber's full feature row with the shared `build_recharge_features()` from `src/features.py`, converts Python `None` values to `NaN`, and re-scores with the saved `outputs/churn_model.joblib`. It asserts that the re-scored probability and the value in `outputs/test_scores.csv` agree to four decimal places.
3. Derives the risk band: High if the probability is at least 0.40, Medium if at least 0.20, otherwise Low.
4. Reads the segment name from `outputs/segments.csv`.
5. Retrieves the top 3 policy chunks with the query `retention offer for a {risk_band} risk subscriber with {tenure_months} months tenure and {n_failed} failed recharges`.
6. Sends a system message starting with `RETENTION BRIEF` (reply with one JSON object only, use only the policy context) and a user message of exactly the form `FACTS:` followed by the five fact lines, a blank line, then `POLICY CONTEXT:` and the three chunks each preceded by `[<file name>]`. `tenure_months` and `failed_recharges_6m` are written as integers.
7. Validates the reply with the Pydantic `RetentionBrief` model (`subscriber_id` string, `risk_band` a `Literal` of High/Medium/Low, `recommended_action` string, `policy_source` string). On a validation failure it retries up to two times, appending the rejected reply as an assistant message and a user message starting with `VALIDATION ERROR:` and repeating the facts and policy context. Repeating the facts inside that same user message matters because the supplied mock reads only the last user message.
8. Checks consistency: the returned `subscriber_id` and `risk_band` must match the ones sent, `policy_source` must be one of the five real policy files *and* one of the three retrieved top-3 chunks actually supplied in `POLICY CONTEXT`, and the action must follow the retention rule. The returned dict also records `attempts` and `consistent`. These consistency checks are advisory: a violation prints a warning and sets `consistent = False` rather than raising (a reply that cannot be parsed into `RetentionBrief` still triggers the retry/raise path). On this run all 15 briefs have `consistent = true`.

**Results:** all **15 / 15** briefs are valid and consistent. The band split is **14 High / 1 Medium**; the one Medium is TP01548. TP01015 has a churn probability of 0.4021, just above the 0.40 cutoff, so it is High on this build; on another library build it could flip to Medium, which is why the counts are reported with the cutoff in mind.

| Recommended action | Count |
|---|---:|
| Auto-renew setup call and 7-day grace extension | 4 |
| Loyalty discount of 15 percent on the next three recharges | 4 |
| Free add-on pack for 2 months | 6 |
| No retention offer; keep monitoring | 1 |

The rule I verified from the policy text is:

| Condition (checked in this order) | Action |
|---|---|
| High risk and `failed_recharges_6m >= 3` | Auto-renew setup call and 7-day grace extension |
| High risk and `tenure_months >= 12` (and fewer than 3 failed recharges) | Loyalty discount of 15 percent on the next three recharges |
| High risk otherwise | Free add-on pack for 2 months |
| Medium or Low risk | No retention offer; keep monitoring |

The order matters: TP00798 has 13 months of tenure but also 3 failed recharges, so it gets the setup call rather than the loyalty discount. Every brief carries `retention_offers_policy.txt` as its source.

`outputs/retention_briefs.jsonl` has one line per subscriber with the facts and the validated brief. The keys are `subscriber_id`, `risk_band`, `recommended_action`, `policy_source`, `segment`, `tenure_months`, `failed_recharges_6m`, `churn_probability`, `attempts` and `consistent`.

**Why the validation matters.** A fluent model reply is not enough on its own. The extraction side checks the JSON shape with Pydantic and retries up to two times with the validation error; the RAG side checks a similarity threshold before calling the model and returns the exact fallback for unanswerable questions; the retention side checks that the source is a real policy file, the risk band matches the re-scored probability, and the action follows the retention rule. I checked the saved CSV/JSONL outputs rather than relying on fluent text.

**Retry evidence.** All 15 real briefs pass on the first attempt, so the retry path is not exercised by the normal run. I added `tests/test_copilot_retry.py`, which replaces `call_llm` with a stub that returns invalid JSON once and then a valid brief. The test asserts that the second attempt contains the rejected reply as an assistant message, a user message starting with `VALIDATION ERROR:` and the repeated facts/policy context, and that the final brief has `attempts = 2` and `consistent = True`. It passes:

```
Brief attempt 1 failed for TP00798: Invalid json output: this is not a JSON object ...
Retry test passed: attempt 1 was rejected, attempt 2 sent the
rejected reply plus VALIDATION ERROR and produced a valid brief.
```

## Limitations and Next Steps

1. **The data is synthetic.** Every subscriber, recharge and ticket was generated by `generate_data.py`. The churn patterns are the generator's patterns, not real Tata Play behaviour, so the model scores show that the pipeline works, not that it would perform this well on real subscribers.
2. **One snapshot and one split.** The churn label is a single April 2026 outcome observed from the 2026-03-31 snapshot. I used one stratified random split, not temporal validation. A real deployment would need rolling windows and out-of-time testing, because subscriber behaviour and the meaning of "churn" change over time.
3. **The LLM is a deterministic mock.** `mock_llm.py` follows fixed rules; it is not a real language model. The prompt comparisons and the extraction counts are exact for this mock, but a real model would make different mistakes. The live-mode switch exists but was not exercised against a real endpoint.
4. **The priority list uses known test outcomes.** Part C's top 15 are test subscribers whose churn outcome is already known. The list illustrates the ranking method; it is not a forward-looking evaluation of who will leave next month.
5. **The retrieval threshold has a thin margin.** The gap between the highest unanswerable similarity (0.304) and the lowest answerable one (0.334) is only about 0.03. A different embedding build or a rephrased question could move a borderline case across the 0.319 threshold.
6. **The spend model's R² is inflated by the synthetic target.** `next_cycle_recharge_inr` is generated from a near-deterministic function of monthly recharge, so the 0.993 test R² is much better than real spend prediction would be.
7. **The churn model choice is not a guarantee.** The RandomForest was selected on validation cost, but the logistic regression had a lower test cost (51,000 versus 54,900). With only 480 test rows, that difference may not be stable; I did not switch after seeing the test result because that would make the test set part of model selection.
8. **The segment names and actions are judgement calls.** K-means numbers are arbitrary labels, and the four names/actions are my business interpretation, not something the clustering proves. K=2 had the best silhouette; I chose K=4 because it gives the retention team four actionable groups.

**Next steps:** add temporal validation and probability calibration; test the prompts against a real hosted model using the existing `LLM_MODE=live` switch; replace the single-label ticket classifier with a multi-label or hierarchical model and add a human review queue for `manual_review`; improve retrieval with section-aware chunks, reranking and a threshold calibrated on more questions; and run a controlled test of the retention offers so the INR 1,200 / INR 300 cost assumptions are replaced by measured effects.
