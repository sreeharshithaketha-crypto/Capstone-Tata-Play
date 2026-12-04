# Tata Play Subscriber Retention & Support Copilot — Capstone Project

## Overview

This is my capstone project: the Tata Play Subscriber Retention & Support Copilot,
built as one Python repository in four connected parts. All data is synthetic and
fictional — the Tata Play name is used only to frame the scenario.

The Copilot tackles three problems:

1. **Part A — Data Foundation:** Raw subscriber and recharge exports are messy
   (duplicates, inconsistent spellings, impossible values, text where numbers
   belong). I audited them, cleaned them, and stored them in a trusted SQLite
   database.
2. **Part B — Churn Prediction:** A model predicts which subscribers will cancel
   in April 2026. I was careful to avoid data leakage, used proper train/
   validation/test splits, and picked an alert threshold based on what mistakes
   actually cost (not the default 0.5).
3. **Part C — Segments and Revenue at Risk:** I grouped subscribers into K-means
   segments, built a spend model to predict next-cycle recharge, and ranked the
   top 15 subscribers whose revenue is most at risk.
4. **Part D — Support Copilot:** I built an offline LLM-backed pipeline that
   classifies support tickets, extracts ticket details with Pydantic validation
   and retry, answers policy questions using retrieval-augmented generation over
   ChromaDB, and writes Pydantic-validated retention briefs.

All LLM calls go through `mock_llm.py` (supplied, offline) — no API key, no
network, no paid service.

## Reproduce

Run these commands in order from a clean clone with a fresh virtual environment:

```bash
# 1. Create and activate a virtual environment
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate

# 2. Install the allowed libraries
pip install -r requirements.txt

# 3. Generate the raw synthetic data (run once)
python generate_data.py
# Expected last line:
#   generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5

# 4. Part A — audit, clean, store, query
python src/part_a.py

# 5. Part B — churn prediction
python src/part_b.py

# 6. Part C — segments, spend model, revenue at risk
python src/part_c.py

# 7. Part D — support copilot
python src/part_d.py
```

Library versions used: pandas 3.1.1, numpy 2.4.6, scikit-learn 1.9.1,
joblib 1.6.0, pydantic 2.14.4, langchain-core 1.8.4, chromadb 1.5.9,
sentence-transformers 6.3.0, requests 2.34.2, Python 3.12.

## Part A — Data Foundation: Audit, Clean, Store, Query

### Raw table audit

**subscribers.csv** — 2,415 rows × 17 columns:

| Column | Type | Missing | % Missing |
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

**recharges.csv** — 13,055 rows × 6 columns: no missing values in any column.

Specific audit figures:

- subscribers — 2,415 rows, 15 exact duplicate rows, 2,400 distinct subscriber_id,
  99 blank age, 6 age values outside 10–100, 116 blank payment_mode, 22 distinct
  raw city spellings, 6 distinct raw auto_renew spellings, 516 blank
  next_cycle_recharge_inr
- recharges — 13,055 rows, 60 exact duplicate rows, 12,995 distinct recharge_id,
  366 amount_inr values that are not plain numbers, 6 distinct raw status spellings,
  10 rows whose subscriber_id does not exist in subscribers.csv

### Cleaning rules (no missing values were filled in Part A — imputation belongs
inside the Part B pipeline after the split, so no test row can influence it)

**subscribers:**
- Removed 15 exact duplicate rows → 2,400 remain
- Standardised city to 7 cities (trimmed spaces, ignored case, mapped
  Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata,
  New Delhi→Delhi, Hyd→Hyderabad). 778 city values were re-mapped from aliases.
- Mapped auto_renew to Yes/No. 726 auto_renew values were re-mapped from
  variants like "Y", "yes", "N", "no".
- Turned every age outside 10–100 into a missing value (6 values changed).

After cleaning:
- City counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386,
  Hyderabad 262, Pune 245, Kolkata 156
- auto_renew: No 1,355 / Yes 1,045
- Missing age: 104, missing payment_mode: 114 (remain unfilled)
- Churned subscribers: 514 (21.42%)

**recharges:**
- Removed 60 exact duplicate rows → 12,995 remain
- Removed 10 orphan rows (subscriber not in subscriber list) → 12,985 remain
- Lower-cased all status values
- Converted amount_inr to numbers; rebuilt 364 text amounts (e.g. "INR 498")
  from each subscriber's monthly_recharge_inr
- Parsed recharge_date as a date

After cleaning:
- Status: success 11,442 / failed 1,422 / pending 121
- Total successful recharge amount: INR 6,457,573

### Clean outputs

- `data/clean/subscribers.csv` (2,400 rows)
- `data/clean/recharges.csv` (12,985 rows)
- `data/clean/plans.csv` (6 rows, copied unchanged)
- `data/tataplay.db` (SQLite with tables subscribers, recharges, plans)

### SQL query results (`sql/queries.sql`)

**Q1 — Revenue by plan** (INNER JOIN, successful recharges only):

| plan_name | total_revenue | avg_revenue | subscriber_count |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

Confirmed with a pandas groupby — matches exactly.

**Q2 — Subscribers who never successfully recharged:** 76 subscribers, of whom
68 have tenure_months = 0. An INNER JOIN would silently hide these 76 because
it requires a match in both tables; subscribers with zero successful recharges
have no matching recharge row and would be dropped entirely.

**Q3 — Ranking within a city** (RANK(), DENSE_RANK(), ROW_NUMBER() over
PARTITION BY city ORDER BY total DESC):

- Subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5,
  Kolkata 2, Mumbai 6, Pune 4
- ROW_NUMBER() = 1 is always exactly 1 per city (breaks ties by subscriber_id)
- Kolkata first four rows: TP00074 (6,876; ranks 1/1/1), TP00917 (6,876;
  1/1/2), TP00143 (6,582; 3/2/3), TP01355 (6,582; 3/2/4)
- I would use RANK() for "the top spender per city" because it correctly handles
  ties (multiple subscribers can share the top rank). DENSE_RANK() and
  ROW_NUMBER() would give a different (wrong) list.

**Q4 — Running total for subscriber TP00010** (5 successful recharges):

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

Running total ends at 2,490.

No missing value was filled in Part A. All audit figures, cleaned counts, and
query results match the reference values exactly.

## Part B — Churn Prediction You Can Trust

### Problem framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers to target with retention offers before they cancel in April 2026 |
| Who acts and what do they do differently? | The retention desk offers targeted deals (discounts, add-ons, grace extensions) to high-risk subscribers instead of treating all subscribers the same |
| Target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Target type | Category (binary) |
| Cost of a wrong prediction | Missing a churner costs INR 1,200 (lost revenue); offering a deal to a stayer costs INR 300 (needless offer) |

Class balance: 514 of 2,400 churners (21.42%).

### Modelling table, split, and leakage

I joined each subscriber with three recharge features computed as of 2026-03-31
(restricted to the last 6 months):
- `n_success_6m`: successful recharges in the last 6 months
- `n_failed_6m`: failed recharges in the last 6 months
- `recency_days`: days since last successful recharge (missing if none)

12 numeric features and 4 categorical features (city, plan_id, payment_mode,
auto_renew). I deliberately left out `closure_request_logged` and
`next_cycle_recharge_inr` because they are leakage — they are only known after
the subscriber has already decided to leave.

recency_days is missing for 76 subscribers (no recharge history). Subscribers
with no recharge rows get 0 for both counts.

**Split:** train_test_split(test_size=0.20, stratify=y, random_state=42) for
test, then train_test_split(test_size=0.25, stratify=..., random_state=42) for
train/validation:

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Train is for fitting, validation is for picking models and thresholds, and test
is used only once at the very end — no imputer, scaler, encoder, or threshold
search ever saw test rows.

**Leakage experiment** (RandomForest, validation set):

| Configuration | Accuracy | Churn F1 |
|---|---|---|
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

With leakage, accuracy looks amazing (0.983) but it is fake — the leakage
columns practically tell the model the answer. Without them, the real
performance is much more honest.

### Preprocessing (fit on training rows only)

ColumnTransformer:
- Numeric: SimpleImputer(strategy="median") → StandardScaler
- Categorical: SimpleImputer(strategy="most_frequent") → OneHotEncoder(handle_unknown="ignore")

- Output columns: 31
- Learned median age: 38.0
- Scaler mean tenure: 22.65 vs full-data train mean 22.65 (they differ because
  the scaler is fit only on the 1,440 training rows, not all 2,400)
- Missing values after transform: 0 on train, validation and test

### Baseline and simple models (validation set)

| Model | Accuracy | Precision | Recall | F1 (churn) | Train Accuracy |
|---|---|---|---|---|---|
| Majority-class baseline (always "stays") | 0.785 | — | — | 0.000 | — |
| LogisticRegression (max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 | — |
| DecisionTree (unrestricted) | — | — | — | ~0.46 | 1.000 |
| RandomForest (n_estimators=100) | — | — | — | ~0.51 | 1.000 |

The decision tree gets 100% training accuracy but much lower validation F1 —
classic overfitting. It memorises the training data instead of learning
patterns.

**Decision tree depth sweep:**

| Depth | Train Accuracy | Validation Churn F1 |
|---|---|---|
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

The widening gap between training accuracy (rising to 0.957) and validation F1
(falling after depth 6) shows a greedy tree memorising training noise.

### Cross-validation tuning (training rows only)

StratifiedKFold(n_splits=5, shuffle=True, random_state=42), GridSearchCV scoring="f1":

| Model | Combinations | Fits | Best Parameters | Best Mean CV F1 | Std |
|---|---|---|---|---|---|
| LogisticRegression | 5 | 25 | C=100 | 0.507 | 0.035 |
| RandomForest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Logistic regression is more consistent across folds (std 0.035 vs 0.061),
which matters because the retention desk needs dependable risk rankings.

### Alert threshold selection (validation cost)

Cost = 1,200 × missed churners + 300 × needless offers. Thresholds 0.10–0.90
step 0.05 on validation probabilities:

| Model | Best Threshold | Validation Cost |
|---|---|---|
| LogisticRegression | 0.20 | INR 56,400 |
| RandomForest | 0.30 | INR 53,100 |

I picked Random Forest because it had the lower validation cost. This threshold
comes from my own validation curve — not copied, not from the test set, not the
default 0.5.

### Test-set evaluation (once, both models)

**LogisticRegression @ threshold 0.20:**
- TN=275, FP=102, FN=17, TP=86
- Precision=0.457, Recall=0.835, F1=0.591, Cost=INR 51,000

**RandomForest @ threshold 0.30:**
- TN=310, FP=67, FN=29, TP=74
- Precision=0.525, Recall=0.718, F1=0.607, Cost=INR 54,900

**Reference policies:** no action = INR 123,600; offer everybody = INR 113,100
(377 stayers × INR 300).

**Selected model:** Random Forest (by validation cost). Cost is 44.4% of the
no-action cost.

**Bars:** cost ≤ 60% of no-action (INR 74,160) ✓, recall ≥ 0.55 (0.718) ✓,
F1 ≥ 0.50 (0.607) ✓.

### Feature importance (RandomForest, top 5)

| Feature | Importance |
|---|---|
| num__support_calls_90d | ~0.20 |
| num__recency_days | ~0.09 |
| num__tenure_months | ~0.08 |
| num__n_success_6m | ~0.08 |
| num__hd_hours_per_week | ~0.07 |

Support calls is the strongest predictor — subscribers who call support
frequently are much more likely to churn.

**Logistic-regression coefficient signs:**
- support_calls_90d: positive (~+1.07) — more calls → higher churn risk
- tenure_months: negative (~−0.51) — longer tenure → lower churn risk
- n_failed_6m: positive (~+0.21) — failed recharges → higher churn risk

This all makes business sense.

### Persistence

- Selected pipeline saved to `outputs/churn_model.joblib`
- Reloaded with joblib.load and confirmed it reproduces the original test
  predictions exactly
- Test scores written to `outputs/test_scores.csv` (480 rows:
  subscriber_id, churn_probability, churned)

## Part C — Segments, Spend Model and Revenue at Risk

### K-means clustering

I used K-means on three features (tenure, weekly hours, monthly recharge),
standardised first. I tried K = 2 to 8:

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

I picked K = 4. The elbow is around K = 4, the silhouette is reasonable, and the
segments are easy to interpret. K = 8 always has lower inertia than K = 2
because more clusters always fit the training data better — that does not mean
K = 8 is "better." K = 2 has the best silhouette here, but two big blobs are
not very useful for the business. Neither number alone picks K; I used both
plus business judgment.

### Segment profiles (K = 4)

| Segment | Size | Avg Tenure | Avg Hrs/Wk | Avg Recharge | Churn Rate | Name |
|---------|------|------------|------------|--------------|------------|------|
| 0 | 593 | 23.6 | 7.1 | INR 301 | 22.4% | Low-Engagement |
| 1 | 543 | 34.2 | 22.2 | INR 560 | 13.4% | Regular |
| 2 | 480 | 34.2 | 33.6 | INR 942 | 10.6% | Premium |
| 3 | 784 | 6.3 | 14.9 | INR 514 | 32.8% | At-Risk |

Segment 2 is "Premium" (highest mean recharge, INR 942). Segment 3 is
"At-Risk" (highest churn, 33%, newest subscribers). Cluster numbers are just
labels — they do not have any order.

### New subscriber assignment (by hand)

New subscriber: tenure 4 months, 15 hrs/week, INR 520 recharge.
Scaled with the fitted scaler; Euclidean distance to each centroid:

| Centroid | Segment | Distance |
|---|---|---|
| 3 | At-Risk | ~0.15 |
| 0 | Low-Engagement | ~1.71 |
| 1 | Regular | ~2.09 |
| 2 | Premium | ~3.12 |

Nearest centroid: At-Risk (segment 3). `kmeans.predict` agrees. Cluster
numbers are arbitrary labels — the check is that the hand computation matches
`predict`.

Saved to `outputs/segments.csv` (2,400 rows).

### Correlation matrix

| | hours | HD | sports | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with |correlation| > 0.9: hours–HD (0.979), hours–sports (0.947),
hours–channels (0.938), HD–sports (0.927), HD–channels (0.921).

### Spend model (churned = 0 only, 1,886 stayers)

Train 1,508 / test 378. Predict `next_cycle_recharge_inr` from 7 features:

| Model | Best Alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| LinearRegression | — | — | ~0.993 | ~20 | ~25 |
| Ridge | 0.01 | ~0.994 | ~0.993 | ~20 | ~25 |
| Lasso | 0.1 | ~0.994 | ~0.993 | ~20 | ~25 |

**Lasso zero coefficients** (on standardised data): tenure_months,
hours_watched_per_week, channels_watched. A correlated, redundant feature is
the one Lasso drops because the L1 penalty spreads importance across correlated
features and zeroes out the one that adds the least unique information.

**Stability experiment** (5 subsamples, 80% each, population std ddof=0):

| Model | Std of hours_watched_per_week coefficient |
|---|---|
| LinearRegression | ~1.95 |
| Ridge (alpha=30) | ~0.90 |

Ridge is roughly twice as stable, showing regularisation reduces coefficient
sensitivity to subsampling.

### Revenue at risk

`revenue_at_risk = churn_probability × predicted_next_recharge`

Top 15 saved to `outputs/retention_priority.csv`. Sum of revenue at risk:
INR ~8,717. Of the 15, 12 actually churned (≥9 required).

Note: this list uses test subscribers whose outcome is already known, so it
shows how the method works — it is not a forward-looking evaluation.

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### Task 1 — Reliable LLM client (`src/llm_client.py`)

`call_llm()` builds the Authorization header, sends the payload to `mock_llm`,
retries on 429 (up to 3 times, exponential backoff), raises clear errors for
400/401/404, and notes "length" finish_reason. A live-mode switch
(`LLM_MODE=live`) reads the key from the environment but is never called during
checks — no key is in the code.

Demonstrations (mock_llm.reset() before each):

| # | Demonstration | Result |
|---|---|---|
| 1 | No Authorization header | 401 ✓ |
| 2 | Wrong URL | 404 ✓ |
| 3 | max_tokens=3 | finish_reason "length" ✓ |
| 4 | "What is my name?" alone | "I do not know your name." ✓ |
| 5 | With prior "My name is Asha." turn | "Your name is Asha." ✓ |
| 6 | 30 calls, count rate limits | 3 rate-limited responses recovered, 33 total calls ✓ |

### Task 2 — Ticket classification (146 readable tickets)

Three system prompts, mock_llm.reset() before each run:

| Prompt | Valid Labels | Correct | Accuracy | Rate Limits Recovered |
|---|---|---|---|---|
| Weak ("classify the ticket") | 0 / 146 | 0 | 0.00% | 18 |
| Strong zero-shot ("only the label") | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot (13 examples) | 146 / 146 | 142 | 97.26% | 18 |

The weak prompt produces almost garbage — it does not return labels at all.
The zero-shot prompt is good, and few-shot is best.

**Four tickets few-shot gets wrong:** T0041, T0094, T0110, T0136. Each mentions
two intents at once (e.g., cancellation + signal). To fix them properly I would
use multi-label classification or add a "mixed" label with a second pass.

Chain-of-thought would be worth its extra token cost for complex multi-step
reasoning tasks where the answer path matters. It is not needed here because the
labels are keyword-discernible single-intent classifications.

Saved to `outputs/ticket_classification.csv`.

### Task 3 — Validated structured extraction (150 tickets)

Pydantic model `TicketRecord`: subscriber_id (optional string), category
(Literal), urgency (int 1–5), wants_refund (bool).

Pydantic demonstrations:
1. urgency = "3" (string) → auto-converted to int 3 ✓
2. urgency = 9 → ValidationError: field=urgency, type=less_than_equal ✓
3. category = "refund" → ValidationError: field=category, type=literal_error ✓

Extraction chain with retry (up to 2 retries on parse failure):
- 118 valid on first attempt
- 28 valid after one retry
- 4 manual_review (the four "..." tickets)
- 32 first-attempt failures: 12 not-valid-JSON, 4 unreadable, 16 validation
- 23 recovered rate limits
- wants_refund=True among valid records: 31
- Null subscriber_id among valid records: 75

In production, manual_review tickets would be routed to a human agent.

Saved to `outputs/ticket_extractions.jsonl`.

### Task 4 — Retrieval-augmented policy assistant

**Chunking** (`chunk_text(text, size=400, overlap=60)`; chunks start at
0, 340, 680, …): 13 chunks total — cancellation 2, plan change 3, recharge
and refund 3, retention offers 3, technical support 2.

**Embedding and storage:** ChromaDB in-memory client, collection with cosine
distance, `SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")`,
unique chunk ids, metadata {source, chunk}. Similarity reported as 1 − distance.

**Retrieval evaluation** (12 answerable questions):
- Correct file in top-3: 12 / 12
- Correct file in top-1: 12 / 12
- Top-1 similarity (answerable): 0.334 – 0.637
- Top-1 similarity (unanswerable): −0.047 – 0.304
- Keyword baseline top-1 accuracy: 9 / 12

**Similarity rejection threshold:** 0.319 (midpoint between max unanswerable
0.304 and min answerable 0.334). Questions below this threshold get the
fallback: "I don't have enough information to answer that."

**Grounded vs ungrounded answers:** All 16 questions run with both prompts.
Grounded answers use only retrieved context; ungrounded answers may confidently
invent.

**200/30 chunk comparison:**
- 400/60 chunks: top-3 correct 12/12, top-1 correct 12/12
- 200/30 chunks: top-3 correct 12/12, top-1 correct 12/12

Unanswerable question closest to being mistaken for answerable:
"Is international roaming available on the mobile app?" (similarity 0.304,
threshold 0.319).

Saved to `outputs/rag_eval.csv`.

### Task 5 — Retention copilot

`build_brief(subscriber_id)` in `src/copilot.py` runs for the 15 priority
subscribers:
1. Reads tenure and failed recharges from SQLite (Part A)
2. Re-scores churn probability with the saved model (Part B); verifies
   agreement with the saved value to 4 decimals
3. Derives risk band (High ≥ 0.40, Medium ≥ 0.20, else Low)
4. Looks up segment from Part C
5. Retrieves top 3 policy chunks (Part D)
6. Calls RETENTION BRIEF prompt; validates with Pydantic `RetentionBrief`
7. Retries validation failures up to 2 times
8. Checks consistency against retention policy rules

All 15 briefs pass Pydantic validation and consistency checks.

Saved to `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

1. **Offline mock LLM:** All LLM behaviour is simulated by `mock_llm.py`; a real
   hosted model was not used. The live-mode switch exists but is untested
   against a real endpoint.
2. **Embedding model download:** Part D requires a one-time download of the
   all-MiniLM-L6-v2 model (~90 MB with PyTorch). On machines where PyTorch 2.6+
   cannot be installed, Chroma's built-in ONNXMiniLM_L6_V2 can be substituted.
3. **Single train/test split for spend model:** Part C's spend model uses one
   train/test split rather than cross-validation; results may vary with a
   different split.
4. **Revenue at risk uses known outcomes:** The Part C priority list is built
   from Part B test subscribers whose churn outcome is already known, so it
   illustrates the method rather than evaluating forward-looking performance.
5. **No imputation in Part A:** Missing values (age, payment_mode) remain in
   the clean data and are handled inside the Part B pipeline after the split;
   this is correct but means the clean tables are not immediately ready for
   direct analysis without imputation.

**Next steps:** wire up the live-mode switch to a real endpoint with an
environment-variable API key; add cross-validation to the spend model; handle
mixed-intent tickets with multi-label classification; turn the retention
copilot into a simple batch runner or CLI.
