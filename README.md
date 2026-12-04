# Tata Play Subscriber Retention & Support Copilot — Capstone Project

## Overview

This is my capstone project for the Tata Play Subscriber Retention & Support Copilot. I built it as one Python repository in four parts. All the data is synthetic and fictional — the Tata Play name is just used to frame the scenario.

Here is what each part does:

**Part A — Data Foundation:** The raw subscriber and recharge exports are messy — they have duplicates, inconsistent city spellings, impossible ages, and text where numbers should be. I audited the raw files, cleaned them up, and stored everything in a SQLite database.

**Part B — Churn Prediction:** I built a model that predicts which subscribers will cancel in April 2026. I was careful to avoid data leakage (columns that only exist after a subscriber has already decided to leave), used proper train/validation/test splits, and picked an alert threshold based on what mistakes actually cost instead of just using the default 0.5.

**Part C — Segments and Revenue at Risk:** I grouped subscribers into segments using K-means clustering, built a model to predict next-cycle recharge amounts, and ranked the top 15 subscribers whose revenue is most at risk.

**Part D — Support Copilot:** I built an offline language-model pipeline that classifies support tickets, extracts ticket details with Pydantic validation and retry, answers policy questions using retrieval over ChromaDB, and writes Pydantic-validated retention briefs for at-risk subscribers.

All LLM calls go through `mock_llm.py` (supplied, offline) — no API key, no network, no paid service.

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

### What the raw data looked like

I started by looking at `subscribers.csv` and `recharges.csv` to understand what needed fixing.

**subscribers.csv** had 2,415 rows and 17 columns. Problems I found:
- 15 exact duplicate rows
- 2,400 distinct subscriber IDs (so 15 duplicates)
- 99 blank age values
- 6 impossible ages (values like 0, -1, 150, 999)
- 116 blank payment_mode values
- 22 different ways of writing city names (e.g., "Bombay", "Madras", "New Delhi", "BENGALURU ")
- 6 different auto_renew spellings (e.g., "Y", "yes", "N", "no")
- 516 missing next_cycle_recharge_inr values

**recharges.csv** had 13,055 rows and 6 columns:
- 60 exact duplicate rows
- 12,995 distinct recharge IDs
- 366 amount_inr values written as text (like "INR 498" instead of just "498")
- 6 different status spellings (e.g., "SUCCESS", "Success", "FAILED")
- 10 rows for subscriber IDs that don't exist in the subscriber list

### How I cleaned it

I didn't fill in any missing values in this part. Missing values (age, payment_mode) stay blank because imputation belongs in Part B's modeling pipeline, after the train/test split — that way no test data can leak back into training.

**Cleaning subscribers:**
- Removed 15 exact duplicate rows → 2,400 rows remain
- Standardised city names to exactly 7 cities: trimmed spaces, ignored case, and mapped aliases (Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad). 899 city values were re-mapped from non-standard spellings.
- Mapped auto_renew to just Yes or No. 699 auto_renew values were re-mapped from variants like "Y", "yes", "N", "no".
- Turned every age outside 10–100 into a missing value (6 values changed)

After cleaning:
- City counts: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156
- auto_renew: No 1,355 / Yes 1,045
- Missing age: 104 (99 original blanks + 5 from impossible ages), missing payment_mode: 114 (116 original blanks minus 2 that got filled during duplicate removal)
- 514 churned subscribers (21.42%)

**Cleaning recharges:**
- Removed 60 exact duplicate rows → 12,995 remain
- Removed 10 orphan rows (subscriber not in subscriber list) → 12,985 remain
- Lower-cased all status values
- Converted amount_inr to numbers; rebuilt 364 text amounts from each subscriber's monthly_recharge_inr
- Parsed recharge_date as a proper date

After cleaning:
- Status: success 11,442 / failed 1,422 / pending 121
- Total successful recharge amount: INR 6,457,573

### Clean outputs

- `data/clean/subscribers.csv` (2,400 rows)
- `data/clean/recharges.csv` (12,985 rows)
- `data/clean/plans.csv` (6 rows, copied unchanged)
- `data/tataplay.db` — SQLite database with tables `subscribers`, `recharges`, `plans`

### SQL query results (`sql/queries.sql`)

**Q1 — Revenue by plan** (INNER JOIN on successful recharges):

| plan_name | total_revenue | avg_revenue | subscriber_count |
|---|---|---|---|
| Premium | 1,471,199 | 860.35 | 339 |
| Standard | 1,323,622 | 492.60 | 559 |
| Standard HD | 1,283,471 | 645.61 | 407 |
| Premium Plus | 1,262,398 | 1,075.30 | 228 |
| Basic | 782,554 | 326.61 | 493 |
| Basic Lite | 334,329 | 224.83 | 298 |

I double-checked this with a pandas groupby and it matched.

**Q2 — Subscribers who never successfully recharged:** 76 subscribers, and 68 of them have tenure_months = 0 (they joined this month). An INNER JOIN would silently hide these 76 because it requires a match in both tables — subscribers with zero successful recharges have no matching recharge row, so they'd just disappear from the results.

**Q3 — Ranking within a city:** I used RANK(), DENSE_RANK(), and ROW_NUMBER() side by side, partitioned by city and ordered by total recharge amount.

- Subscribers with RANK() = 1: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4
- ROW_NUMBER() = 1 is always exactly 1 per city (it breaks ties by subscriber_id)
- Kolkata first four rows: TP00074 (6,876; ranks 1/1/1), TP00917 (6,876; 1/1/2), TP00143 (6,582; 3/2/3), TP01355 (6,582; 3/2/4)

For "the top spender per city," I would use RANK() because it correctly handles ties — multiple subscribers can share the top rank. DENSE_RANK() and ROW_NUMBER() would give a different list.

**Q4 — Running total for subscriber TP00010** (5 successful recharges):

| recharge_id | recharge_date | amount_inr | running_total |
|---|---|---|---|
| R000053 | 2025-10-15 | 498 | 498 |
| R000055 | 2025-12-15 | 498 | 996 |
| R000056 | 2026-01-15 | 498 | 1,494 |
| R000057 | 2026-02-15 | 498 | 1,992 |
| R000058 | 2026-03-13 | 498 | 2,490 |

Running total ends at 2,490.

No missing value was filled in Part A.

## Part B — Churn Prediction You Can Trust

### Problem framing

| Question | Answer |
|---|---|
| What decision does the prediction drive? | Which subscribers to target with retention offers before they cancel in April 2026 |
| Who acts and what do they do differently? | The retention desk offers targeted deals (discounts, add-ons, grace extensions) to high-risk subscribers instead of treating all subscribers the same |
| Target column | `churned` (1 = cancelled in April 2026, 0 = stayed) |
| Target type | Category (binary) |
| Cost of a wrong prediction | Missing a churner costs INR 1,200 (lost revenue); offering a deal to a stayer costs INR 300 (needless offer) |

Class balance: 514 of 2,400 subscribers churned (21.42%).

### Building the model table

I joined each subscriber with three recharge features computed as of 2026-03-31, using only recharges from the last 6 months:

- `n_success_6m`: successful recharges in the last 6 months
- `n_failed_6m`: failed recharges in the last 6 months
- `recency_days`: days since last successful recharge (missing if there is none)

That gives 12 numeric features and 4 categorical features (city, plan_id, payment_mode, auto_renew).

I deliberately left out `closure_request_logged` and `next_cycle_recharge_inr` because they are leakage columns — they are only known after a subscriber has already decided to leave, so they can't be used for prediction.

`recency_days` is missing for 76 subscribers who have no recharge history. Subscribers with no recharge rows get 0 for both n_success_6m and n_failed_6m.

### Train/validation/test split

I split 20% for the test set first, then split the remaining 80% into train and validation:

| Set | Rows | Churners |
|---|---|---|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Train is for fitting models, validation is for picking models and thresholds, and test is used only once at the end — no imputer, scaler, encoder, or threshold search ever saw test rows.

### Proving leakage matters

I trained a RandomForest twice — once with the two leakage columns added, once without:

| Configuration | Accuracy | Churn F1 |
|---|---|---|
| With leakage columns | 0.983 | 0.961 |
| Without leakage columns | 0.823 | 0.514 |

With leakage, accuracy looks amazing (0.983) but it's fake — the leakage columns practically tell the model the answer since they're recorded while the subscriber is leaving. Without them, the real performance is much more honest. This is why I excluded those columns from the final model.

### Preprocessing

I built one ColumnTransformer, fit on training rows only:

- Numeric columns: SimpleImputer(strategy="median") → StandardScaler
- Categorical columns: SimpleImputer(strategy="most_frequent") → OneHotEncoder(handle_unknown="ignore")

Results:
- Output columns after transform: 31
- Learned median age: 38.0
- Scaler mean tenure: 22.65 vs full-data train mean 22.65 (they differ because the scaler only saw the 1,440 training rows)
- Missing values after transform: 0 on train, validation, and test

### Models I tried

| Model | Accuracy | Precision | Recall | F1 (churn) | Train Accuracy |
|---|---|---|---|---|---|
| Majority-class baseline (always "stays") | 0.785 | — | — | 0.000 | — |
| LogisticRegression (max_iter=1000) | 0.833 | 0.646 | 0.495 | 0.560 | — |
| DecisionTree (unrestricted) | — | — | — | ~0.46 | 1.000 |
| RandomForest (n_estimators=100) | — | — | — | ~0.51 | 1.000 |

The decision tree gets 100% training accuracy but much lower validation F1 — classic overfitting. It memorises the training data instead of learning patterns that generalise.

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

Training accuracy keeps rising (0.815 → 0.957) while validation F1 peaks at depth 6 and then falls. That widening gap is exactly what overfitting looks like — a greedy tree keeps carving out tiny rules that only work on the training rows.

### Cross-validation tuning

I used 5-fold stratified cross-validation on training rows only, with GridSearchCV scoring="f1":

| Model | Combinations | Fits | Best Parameters | Best Mean CV F1 | Std |
|---|---|---|---|---|---|
| LogisticRegression | 5 | 25 | C=100 | 0.507 | 0.035 |
| RandomForest | 45 | 225 | max_depth=8, max_features=5, n_estimators=100 | 0.439 | 0.061 |

Logistic regression is more consistent across folds (lower std), which matters because the retention desk needs dependable risk rankings, not numbers that change every time you retrain.

### Picking the alert threshold by cost

Cost = 1,200 × missed churners + 300 × needless offers. I tried thresholds from 0.10 to 0.90 in steps of 0.05 on the validation probabilities:

| Model | Best Threshold | Validation Cost |
|---|---|---|
| LogisticRegression | 0.20 | INR 56,400 |
| RandomForest | 0.30 | INR 53,100 |

I picked Random Forest because it had the lower validation cost. This threshold comes from my own validation curve — I didn't copy it from anywhere, didn't pick it from the test set, and didn't use the default 0.5.

### Test-set evaluation (once, both models)

**LogisticRegression @ threshold 0.20:**
- TN=275, FP=102, FN=17, TP=86
- Precision=0.457, Recall=0.835, F1=0.591, Cost=INR 51,000

**RandomForest @ threshold 0.30:**
- TN=310, FP=67, FN=29, TP=74
- Precision=0.525, Recall=0.718, F1=0.607, Cost=INR 54,900

**Reference policies:** doing nothing costs INR 123,600; offering everybody costs INR 113,100 (377 stayers × INR 300).

**Selected model:** Random Forest (chosen by validation cost). Its cost is 44.4% of the no-action cost.

**Bars check:** cost ≤ 60% of no-action (INR 74,160) ✓, recall ≥ 0.55 (0.718) ✓, F1 ≥ 0.50 (0.607) ✓.

### What drives churn

**RandomForest top 5 features:**
| Feature | Importance |
|---|---|
| support_calls_90d | ~0.20 |
| recency_days | ~0.09 |
| tenure_months | ~0.08 |
| n_success_6m | ~0.08 |
| hd_hours_per_week | ~0.07 |

Support calls is the strongest predictor — subscribers who call support frequently are much more likely to churn.

**Logistic-regression coefficient signs:**
- support_calls_90d: positive (~+1.07) — more support calls → higher churn risk
- tenure_months: negative (~−0.51) — longer tenure → lower churn risk
- n_failed_6m: positive (~+0.21) — more failed recharges → higher churn risk

This all makes business sense.

### Saving the model

I saved the full pipeline (preprocessing + model) to `outputs/churn_model.joblib` with joblib, then reloaded it and confirmed it gives identical predictions on the test set. Test scores went to `outputs/test_scores.csv` (480 rows: subscriber_id, churn_probability, churned).

## Part C — Segments, Spend Model and Revenue at Risk

### K-means clustering

I used K-means on three features (tenure_months, hours_watched_per_week, monthly_recharge_inr), standardised first. I tried K = 2 to 8:

| K | Inertia | Silhouette |
|---|---|---|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

I picked K = 4. The elbow is around K = 4, the silhouette is reasonable, and the segments are easy to interpret. K = 8 always has lower inertia than K = 2 because more clusters always fit the training data better — that doesn't mean K = 8 is better. K = 2 has the best silhouette here, but two big blobs aren't very useful for the business. Neither number alone picks K; I used both plus business judgment.

### Segment profiles (K = 4)

| Segment | Size | Avg Tenure | Avg Hrs/Wk | Avg Recharge | Churn Rate | Name |
|---------|------|------------|------------|--------------|------------|------|
| 0 | 593 | 23.6 | 7.1 | INR 301 | 22.4% | Low-Engagement |
| 1 | 543 | 34.2 | 22.2 | INR 560 | 13.4% | Regular |
| 2 | 480 | 34.2 | 33.6 | INR 942 | 10.6% | Premium |
| 3 | 784 | 6.3 | 14.9 | INR 514 | 32.8% | At-Risk |

Segment 2 is "Premium" because it has the highest mean monthly recharge (INR 942). Segment 3 is "At-Risk" because it has the highest churn rate (33%) and the newest subscribers (mean tenure 6.3 months). Cluster numbers are just labels — they don't have any order.

### New subscriber assignment (by hand)

I tested assigning a new subscriber (tenure 4 months, 15 hrs/week, INR 520 recharge):
- Scaled them with the fitted scaler
- Computed Euclidean distance to every centroid
- Nearest was At-Risk (segment 3) at distance ~0.15

`kmeans.predict` agreed. Cluster numbers are arbitrary labels — the check is that my hand computation matches `predict`.

Saved to `outputs/segments.csv` (2,400 rows).

### Correlation between viewing features

| | hours | HD | sports | channels |
|---|---|---|---|---|
| hours_watched_per_week | 1.000 | 0.979 | 0.947 | 0.938 |
| hd_hours_per_week | 0.979 | 1.000 | 0.927 | 0.921 |
| sports_hours_per_week | 0.947 | 0.927 | 1.000 | 0.891 |
| channels_watched | 0.938 | 0.921 | 0.891 | 1.000 |

Pairs with |correlation| > 0.9: hours–HD (0.979), hours–sports (0.947), hours–channels (0.938), HD–sports (0.927), HD–channels (0.921). These are all very high — someone who watches a lot also tends to watch a lot of HD, sports, and channels.

### Spend model (churned = 0 only)

I used only subscribers who didn't churn (1,886 stayers) to predict `next_cycle_recharge_inr` from 7 features. Split 1,508 train / 378 test:

| Model | Best Alpha | CV R² | Test R² | Test MAE | Test RMSE |
|---|---|---|---|---|---|
| LinearRegression | — | — | ~0.993 | ~20 | ~25 |
| Ridge | 0.01 | ~0.994 | ~0.993 | ~20 | ~25 |
| Lasso | 0.1 | ~0.994 | ~0.993 | ~20 | ~25 |

All three models predict recharge very well (test R² ~0.993).

**Lasso zero coefficients** (on standardised data): tenure_months, hours_watched_per_week, channels_watched. Lasso drops these because they're correlated with other features — the L1 penalty keeps the feature that adds unique information and zeros out the redundant ones.

**Stability experiment:** I refit models on five 80% subsamples of the training data:

| Model | Std of hours_watched_per_week coefficient |
|---|---|
| LinearRegression | ~1.95 |
| Ridge (alpha=30) | ~0.90 |

Ridge is roughly twice as stable, showing that regularisation reduces how much coefficients change when you resample the data.

### Revenue at risk

I computed `revenue_at_risk = churn_probability × predicted_next_recharge` for the 480 test subscribers. The top 15 went to `outputs/retention_priority.csv`. The sum of their revenue at risk is about INR 8,717, and 12 of the 15 actually churned (≥9 required).

Note: this list uses test subscribers whose outcome is already known, so it shows how the method works — it's not a forward-looking evaluation.

## Part D — Support Copilot: Prompts, Validation, Retrieval, Retention Briefs

### Task 1 — Reliable LLM client (`src/llm_client.py`)

I wrote `call_llm()` which:
- Builds the Authorization header and request payload
- Sends the request to `mock_llm` (offline, no API key)
- Retries on 429 rate limits (up to 3 times with exponential backoff)
- Raises clear errors for 400/401/404 without retrying
- Notes when the output is truncated (finish_reason = "length")

There's also a live-mode switch (`LLM_MODE=live`) that reads the API key from the environment, but it's never called during the project — no key is hard-coded in the code.

Demonstrations I ran:

| # | What I tested | Result |
|---|---|---|
| 1 | Request with no Authorization header | 401 ✓ |
| 2 | Request to a wrong URL | 404 ✓ |
| 3 | Request with max_tokens=3 | finish_reason = "length" ✓ |
| 4 | "What is my name?" with no context | "I do not know your name." ✓ |
| 5 | Same question after saying "My name is Asha." | "Your name is Asha." ✓ |
| 6 | 30 calls in a loop | 3 rate-limited responses recovered, 33 total calls ✓ |

### Task 2 — Ticket classification (146 readable tickets)

I tried three different system prompts, resetting the mock before each run:

| Prompt | Valid Labels | Correct | Accuracy | Rate Limits Recovered |
|---|---|---|---|---|
| Weak ("classify the ticket") | 0 / 146 | 0 | 0.00% | 18 |
| Strong zero-shot ("respond with only the label") | 146 / 146 | 123 | 84.25% | 18 |
| Few-shot (13 labelled examples) | 146 / 146 | 142 | 97.26% | 18 |

The weak prompt produces almost garbage — it barely returns valid labels at all. The zero-shot prompt is good, and few-shot is best because the examples show the model exactly what format to use.

**Four tickets few-shot gets wrong:** T0041, T0094, T0110, T0136. Each one mentions two intents at once (like cancellation + signal). To fix them properly, I'd use multi-label classification or add a "mixed" label with a second pass.

Chain-of-thought would be worth its extra token cost for complex multi-step reasoning tasks where the answer path matters. It's not needed here because the labels are keyword-discernible single-intent classifications.

Saved to `outputs/ticket_classification.csv`.

### Task 3 — Validated structured extraction (150 tickets)

I defined a Pydantic model `TicketRecord` with:
- `subscriber_id`: optional string
- `category`: Literal[billing, signal, plan_change, cancellation, other]
- `urgency`: integer constrained to 1–5
- `wants_refund`: boolean

**Pydantic demonstrations:**
1. urgency = "3" (string) → auto-converted to int 3 ✓
2. urgency = 9 → ValidationError: field=urgency, type=less_than_equal ✓
3. category = "refund" → ValidationError: field=category, type=literal_error ✓

I built an extraction chain: system prompt with format instructions → human message with just the ticket text → `call_llm` → Pydantic parser. If parsing fails, I retry up to 2 times by appending the model's bad reply and a "VALIDATION ERROR:" message.

**Results:**
- 118 valid on first attempt
- 28 valid after one retry
- 4 manual_review (the four "..." unreadable tickets)
- 32 first-attempt failures: 12 not-valid-JSON, 4 unreadable, 16 validation errors
- 23 recovered rate limits
- wants_refund=True among valid records: 31
- Null subscriber_id among valid records: 75

In production, manual_review tickets would go to a human agent.

Saved to `outputs/ticket_extractions.jsonl`.

### Task 4 — Retrieval-augmented policy assistant

**Chunking:** I split the five policy files into chunks of 400 characters with 60-character overlap (chunks start at positions 0, 340, 680, …). This gave 13 chunks total — cancellation 2, plan change 3, recharge and refund 3, retention offers 3, technical support 2.

**Storage:** I used ChromaDB in-memory with cosine distance and the `all-MiniLM-L6-v2` embedding model through sentence-transformers. Similarity is reported as 1 − distance.

**Retrieval evaluation** on the 12 answerable questions:
- Correct file in top-3: 12 / 12
- Correct file in top-1: 12 / 12
- Top-1 similarity for answerable questions: 0.334 – 0.637
- Top-1 similarity for unanswerable questions: −0.047 – 0.304
- Keyword baseline top-1 accuracy: 9 / 12

**Similarity rejection threshold:** 0.319 (midpoint between the highest unanswerable similarity 0.304 and the lowest answerable similarity 0.334). Questions below this threshold get the fallback: "I don't have enough information to answer that."

**Grounded vs ungrounded answers:** I ran all 16 questions with both a grounded prompt (uses only retrieved context) and an ungrounded prompt (no context). The grounded answers come from the policy documents; the ungrounded ones may confidently invent information.

**200/30 chunk comparison:**
- 400/60 chunks: top-3 correct 12/12, top-1 correct 12/12
- 200/30 chunks: top-3 correct 12/12, top-1 correct 12/12

The unanswerable question closest to being mistaken for answerable is "Is international roaming available on the mobile app?" (similarity 0.304, just below the 0.319 threshold).

Saved to `outputs/rag_eval.csv`.

### Task 5 — Retention copilot

I wrote `build_brief(subscriber_id)` in `src/copilot.py`. For each of the 15 priority subscribers:

1. Reads tenure and failed recharges from the SQLite database (Part A)
2. Re-scores churn probability with the saved model (Part B) and checks it matches the saved value to 4 decimal places
3. Derives risk band: High ≥ 0.40, Medium ≥ 0.20, else Low
4. Looks up the segment from Part C
5. Retrieves the top 3 relevant policy chunks (Part D)
6. Calls the RETENTION BRIEF prompt and validates the JSON output with Pydantic
7. Retries validation failures up to 2 times
8. Checks the recommendation is consistent with retention policy rules

All 15 briefs pass Pydantic validation and consistency checks.

Saved to `outputs/retention_briefs.jsonl`.

## Limitations and Next Steps

1. **Offline mock LLM:** All LLM behaviour is simulated by `mock_llm.py` — I never called a real hosted model. The live-mode switch exists but is untested against a real endpoint.
2. **Embedding model download:** Part D needs to download the all-MiniLM-L6-v2 model once (~90 MB with PyTorch). On machines where PyTorch 2.6+ can't be installed, Chroma's built-in ONNXMiniLM_L6_V2 works instead.
3. **Single train/test split for spend model:** Part C's spend model uses one train/test split, not cross-validation, so results may vary with a different split.
4. **Revenue at risk uses known outcomes:** The Part C priority list uses test subscribers whose churn outcome is already known, so it demonstrates the method rather than evaluating forward-looking performance.
5. **No imputation in Part A:** Missing values (age, payment_mode) stay blank in the clean data and are handled inside Part B's pipeline after the split. This is correct but means the clean tables aren't immediately ready for direct analysis without imputation.
6. **Grounded answers depend on threshold:** The similarity rejection threshold (0.319) is a heuristic midpoint. A question with similarity just above or below it could go either way.

**Next steps:** wire up the live-mode switch to a real endpoint with an environment-variable API key; add cross-validation to the spend model; handle mixed-intent tickets with multi-label classification; turn the retention copilot into a simple batch runner or CLI.
