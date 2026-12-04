# Tata Play Subscriber Retention & Support Copilot

This is my capstone project for the Tata Play Subscriber Retention & Support Copilot. I built it as one Python repository in four parts. All the data is synthetic and fictional — the Tata Play name is just used to frame the scenario.

Here's what the Copilot does, in plain terms:

- **Part A** takes the messy raw exports (duplicates, weird spellings, text where numbers should be) and cleans them up into a proper SQLite database.
- **Part B** builds a model that predicts which subscribers will cancel next month, being careful about data leakage and picking an alert threshold based on what mistakes actually cost.
- **Part C** groups subscribers into segments, predicts how much each one would recharge next cycle, and ranks the ones whose revenue is most at risk.
- **Part D** adds the language side: classifying support tickets, extracting ticket details with validation, answering policy questions from the company's documents, and writing retention briefs for at-risk subscribers.

Every LLM call goes through `mock_llm.py` (supplied, offline) — no API key, no network, no paid service.

## How to reproduce

I ran these commands in order from a fresh clone:

1. `python -m venv .venv` then activate it
   - Windows: `.venv\Scripts\activate`
   - Mac/Linux: `source .venv/bin/activate`
2. `pip install -r requirements.txt`
3. `python generate_data.py`
   - Last line should print: `generated: subscribers=2415 recharges_raw=13055 tickets=150 policy_files=5`
4. `python src/part_a.py`
5. `python src/part_b.py`
6. `python src/part_c.py`
7. `python src/part_d.py`

I used Python 3.12.10 with these library versions: pandas 3.1.1, numpy 2.5.5, scikit-learn 1.9.1, joblib 1.6.0, pydantic 2.14.4, langchain-core 1.9.0, chromadb 1.5.9, sentence-transformers 6.3.0, requests 2.34.2.

## Part A — Cleaning the data

### What the raw data looked like

I started by auditing `subscribers.csv` and `recharges.csv`. Here's what I found:

**subscribers.csv** (2,415 rows): 15 exact duplicate rows, 2,400 distinct subscriber IDs, 99 blank age values, 6 impossible ages (0, -1, 150, 999), 116 blank payment modes, 22 different ways of writing cities, 6 different auto_renew spellings, and 516 missing next-cycle recharge amounts.

**recharges.csv** (13,055 rows): 60 duplicates, 12,995 distinct recharge IDs, 366 amounts written as text (like "INR 498"), 6 different status spellings, and 10 rows for subscribers that don't exist.

### How I cleaned it

I didn't fill in any missing values in this part — I left them blank because imputation belongs in the modeling step after the train/test split, so no test data can leak in.

For **subscribers**:
- Removed the 15 duplicate rows → 2,400 remain
- Standardized city names to exactly 7 (trimmed spaces, ignored case, mapped Bangalore→Bengaluru, Bombay→Mumbai, Madras→Chennai, Calcutta→Kolkata, New Delhi→Delhi, Hyd→Hyderabad)
- Mapped auto_renew to just Yes or No
- Turned ages outside 10–100 into missing values

After cleaning: Mumbai 524, Delhi 436, Chennai 391, Bengaluru 386, Hyderabad 262, Pune 245, Kolkata 156. Auto-renew: No 1,355 / Yes 1,045. 104 ages and 114 payment modes still missing. 514 subscribers churned (21.42%).

For **recharges**:
- Removed 60 duplicates → 12,995 remain
- Dropped 10 rows whose subscriber isn't in the subscriber list → 12,985 remain
- Lower-cased all status values
- Converted amount_inr to numbers; rebuilt 364 text amounts from each subscriber's monthly recharge
- Parsed recharge_date as a real date

After cleaning: success 11,442 / failed 1,422 / pending 121. Total successful recharge amount: INR 6,457,573.

### Outputs

- `data/clean/subscribers.csv`, `data/clean/recharges.csv`, `data/clean/plans.csv`
- `data/tataplay.db` (SQLite with tables subscribers, recharges, plans)

### SQL queries (`sql/queries.sql`)

**Q1 — Revenue by plan:** Premium made the most (INR 1,471,199), then Standard (INR 1,323,622), Standard HD (INR 1,283,471), Premium Plus (INR 1,262,398), Basic (INR 782,554), Basic Lite (INR 334,329). I double-checked this with a pandas groupby and it matched.

**Q2 — Subscribers who never successfully recharged:** 76 subscribers, and 68 of them joined this month (tenure = 0). An INNER JOIN would hide these 76 entirely because they have no matching recharge row — you'd never know they exist.

**Q3 — Ranking spenders within each city:** I used RANK(), DENSE_RANK() and ROW_NUMBER() side by side. RANK() = 1 counts: Bengaluru 10, Chennai 10, Delhi 5, Hyderabad 5, Kolkata 2, Mumbai 6, Pune 4. ROW_NUMBER() = 1 is always exactly 1 per city because it breaks ties arbitrarily. For "top spender per city" I'd use RANK() since it handles ties properly — the others would give a wrong list.

**Q4 — Running total for subscriber TP00010:** 5 successful recharges, running total ends at INR 2,490.

## Part B — Churn prediction

### Setting up the problem

The retention desk wants to know who's likely to cancel so they can offer a deal before they leave.

- Target: `churned` (1 = cancelled in April 2026, 0 = stayed)
- This is a category (yes/no), not a number
- Cost of missing a churner: INR 1,200 (lost revenue)
- Cost of offering a deal to someone who would've stayed: INR 300

Class balance: 514 of 2,400 subscribers churned (21.42%).

### Building the model table

I joined each subscriber with three recharge features computed as of 2026-03-31:
- `n_success_6m`: successful recharges in the last 6 months
- `n_failed_6m`: failed recharges in the last 6 months
- `recency_days`: days since last successful recharge (missing if none)

12 numeric features and 4 categorical features (city, plan_id, payment_mode, auto_renew). I deliberately left out `closure_request_logged` and `next_cycle_recharge_inr` because they're leakage — they're only known after the subscriber has already decided to leave.

### Train/validation/test split

I split 20% for test first, then split the rest into train/validation:

| Set | Rows | Churners |
|-----|------|----------|
| Train | 1,440 | 308 |
| Validation | 480 | 103 |
| Test | 480 | 103 |

Train is for fitting, validation is for picking models and thresholds, and test is used only once at the very end.

### Proving leakage matters

I trained a RandomForest twice — once with the two leakage columns added, once without:

| | Accuracy | Churn F1 |
|---|---|---|
| With leakage | 0.983 | 0.961 |
| Without leakage | 0.823 | 0.514 |

With leakage, accuracy looks amazing (0.983) but it's fake — the leakage columns practically tell the model the answer. Without them, the real performance is much more honest.

### Models I tried

- Majority baseline (always predict "stays"): accuracy 0.785, F1 = 0
- Logistic Regression: accuracy 0.833, precision 0.646, recall 0.495, F1 0.560
- Decision tree (no depth limit): training accuracy 1.000, validation F1 ~0.46
- Random Forest (default): training accuracy 1.000, validation F1 ~0.51

The decision tree gets 100% training accuracy but much lower validation F1 — classic overfitting. It memorizes the training data instead of learning patterns.

I swept tree depth from 1 to 10. Training accuracy kept rising (0.815 → 0.957) but validation F1 peaked at depth 6 (~0.545) and then fell. The gap between train and validation keeps growing, which is exactly what overfitting looks like — a greedy tree keeps carving out tiny rules that only apply to the training rows.

### Cross-validation tuning

I used 5-fold stratified cross-validation on training data only:

- Logistic Regression (C ∈ {0.01, 0.1, 1, 10, 100}): 5 combinations, 25 fits. Best C = 100, CV F1 0.507 (std 0.035)
- Random Forest (n_estimators ∈ {50,100,150}, max_depth ∈ {3,4,5,6,8}, max_features ∈ {3,4,5}): 45 combinations, 225 fits. Best: depth 8, max_features 5, n_estimators 100, CV F1 0.439 (std 0.061)

Logistic regression is more consistent across folds (lower std), which matters because the retention desk needs dependable risk rankings, not numbers that change every time you retrain.

### Picking the alert threshold by cost

I tried thresholds from 0.10 to 0.90 in steps of 0.05 on the validation set, using cost = 1,200 × missed churners + 300 × needless offers:

| Model | Best threshold | Validation cost |
|-------|---------------|-----------------|
| Logistic Regression | 0.20 | INR 56,400 |
| Random Forest | 0.30 | INR 53,100 |

I picked Random Forest because it had the lower validation cost. I chose this threshold from my own validation curve — not copied from anywhere, not from the test set, and not the default 0.5.

### Test set results (Random Forest @ threshold 0.30)

| | Count |
|---|---|
| True negatives | 310 |
| False positives | 67 |
| False negatives | 29 |
| True positives | 74 |

- Precision: 0.525
- Recall: 0.718
- F1: 0.607
- Total cost: INR 54,900

For comparison: doing nothing costs INR 123,600; offering everyone costs INR 144,000. My model costs 44.4% of doing nothing.

It passes all the bars: cost under 60% of no-action (INR 74,160), recall above 0.55 (0.718), F1 above 0.50 (0.607).

### What drives churn

The Random Forest's top 5 features:
1. support_calls_90d (~0.20) — more support calls = more likely to churn
2. recency_days (~0.09) — longer since last recharge = riskier
3. tenure_months (~0.08) — newer subscribers churn more
4. n_success_6m (~0.08)
5. hd_hours_per_week (~0.07)

Logistic regression signs: support_calls_90d is positive (more calls → higher risk), tenure_months is negative (longer tenure → lower risk), n_failed_6m is positive (failed recharges → higher risk). This all makes business sense.

### Saving the model

I saved the full pipeline (preprocessing + model) to `outputs/churn_model.joblib` with joblib, then reloaded it and confirmed it gives identical predictions on the test set. Test scores went to `outputs/test_scores.csv` (480 rows: subscriber_id, churn_probability, churned).

No imputer, scaler, encoder, or threshold search ever saw test data. The order was: train → fit everything → validation → pick models/threshold → test → evaluate once.

## Part C — Segments, spend model, revenue at risk

### Clustering subscribers

I used K-means on three features (tenure, weekly hours, monthly recharge), standardised first. I tried K = 2 to 8:

| K | Inertia | Silhouette |
|---|---------|------------|
| 2 | 3,728.2 | 0.420 |
| 3 | 2,813.0 | 0.346 |
| 4 | 2,193.9 | 0.340 |
| 5 | 1,781.1 | 0.343 |
| 6 | 1,502.5 | 0.344 |
| 7 | 1,292.8 | 0.364 |
| 8 | 1,191.4 | 0.336 |

I picked K = 4. The elbow is around K = 4, the silhouette is reasonable, and the segments are easy to interpret. K = 8 always has lower inertia than K = 2 because more clusters always fit the training data better — that doesn't mean K = 8 is "better." K = 2 has the best silhouette here, but two big blobs aren't very useful for the business. Neither number alone picks K; I used both plus business judgment.

### The four segments (K = 4)

| Segment | Size | Avg tenure | Avg hrs/wk | Avg recharge | Churn rate | Name |
|---------|------|------------|------------|--------------|------------|------|
| 0 | 593 | 23.6 | 7.1 | INR 301 | 22.4% | Low-Engagement |
| 1 | 543 | 34.2 | 22.2 | INR 560 | 13.4% | Regular |
| 2 | 480 | 34.2 | 33.6 | INR 942 | 10.6% | Premium |
| 3 | 784 | 6.3 | 14.9 | INR 514 | 32.8% | At-Risk |

Segment 2 is "Premium" (highest recharge, INR 942). Segment 3 is "At-Risk" (highest churn, 33%, newest subscribers). Cluster numbers are just labels — they don't have any order.

I also tested assigning a new subscriber (tenure 4 months, 15 hrs/week, INR 520 recharge) by hand: I scaled them, computed distance to every centroid, and the nearest was At-Risk at distance ~0.15. `kmeans.predict` agreed. I saved all 2,400 segment assignments to `outputs/segments.csv`.

### Correlation between viewing features

hours–HD: 0.979, hours–sports: 0.947, hours–channels: 0.938, HD–sports: 0.927, HD–channels: 0.921. These are all very high — someone who watches a lot also watches a lot of HD, sports, and channels. sports–channels (0.891) is just below the 0.9 line.

### Predicting next-cycle recharge

I used only subscribers who didn't churn (1,886 stayers) to predict `next_cycle_recharge_inr` from 7 features. Split 1,508 train / 378 test.

| Model | Best alpha | Test R² | Test MAE | Test RMSE |
|-------|-----------|---------|----------|-----------|
| Linear Regression | — | ~0.993 | ~20 | ~25 |
| Ridge | 0.01 | ~0.993 | ~20 | ~25 |
| Lasso | 0.1 | ~0.993 | ~20 | ~25 |

All three models predict recharge really well (R² ~0.993). Lasso with alpha 0.1 zeroed out three coefficients: tenure_months, hours_watched_per_week, channels_watched. This happens because those features are correlated with others — Lasso keeps the one that adds unique information and drops the redundant ones.

I also did a stability check: refit on five 80% subsamples. Linear regression's hours coefficient bounced around (std ~1.95) while Ridge's was much steadier (std ~0.90). Regularisation really does help stability.

### Revenue at risk

For the 480 test subscribers, I computed `revenue_at_risk = churn_probability × predicted_next_recharge`. The top 15 went to `outputs/retention_priority.csv`. The sum of their revenue at risk is about INR 8,717, and 12 of the 15 actually churned (well above the 9 needed).

Note: this list uses test subscribers whose outcome is already known, so it shows how the method works — it's not a forward-looking evaluation.

## Part D — Support copilot

### LLM client (`src/llm_client.py`)

I wrote `call_llm()` that builds the Authorization header, sends the payload to `mock_llm`, retries on 429 (up to 3 times, backing off), and raises clear errors for 400/401/404. There's also a live-mode switch (`LLM_MODE=live`) that reads the key from the environment, but I never actually call a real endpoint during the project — no key is in the code.

I demonstrated:
- No auth header → 401 ✓
- Wrong URL → 404 ✓
- max_tokens=3 → finish_reason "length" ✓
- "What is my name?" alone → "I do not know your name." ✓
- With a prior "My name is Asha." turn → "Your name is Asha." ✓
- 30 calls → exactly 3 rate-limited responses, recovered with retries, 33 total calls ✓

### Classifying tickets (146 readable tickets)

I tried three system prompts, resetting the mock before each:

| Prompt | Valid labels | Correct | Accuracy |
|--------|-------------|---------|----------|
| Weak ("classify the ticket") | 0/146 | 0 | 0% |
| Strong zero-shot ("only the label") | 146/146 | 123 | 84.25% |
| Few-shot (13 examples) | 146/146 | 142 | 97.26% |

The weak prompt produces almost garbage — it doesn't return labels at all. The zero-shot prompt is good, and few-shot is best. The 4 tickets few-shot gets wrong (T0041, T0094, T0110, T0136) all mention two things at once (like cancellation + signal). To fix them properly I'd use multi-label classification or add a "mixed" label.

I saved results to `outputs/ticket_classification.csv`.

### Extracting ticket details

I defined a Pydantic model `TicketRecord` with subscriber_id, category (billing/signal/plan_change/cancellation/other), urgency (1–5), and wants_refund.

Quick Pydantic demo:
- urgency = "3" (string) → auto-converted to int 3 ✓
- urgency = 9 → ValidationError (outside 1–5) ✓
- category = "refund" → ValidationError (not an allowed category) ✓

I ran all 150 tickets through the extraction chain with retry: if the model returns bad JSON or a validation error, I append a "VALIDATION ERROR" message and let it try again, up to 2 retries. Tickets that still fail go to manual review without crashing the run.

Results: 118 valid first try, 28 valid after one retry, 4 manual review (the four "..." unreadable tickets). 32 first-attempt failures: 12 weren't valid JSON, 4 were unreadable, 16 had validation issues. Saved to `outputs/ticket_extractions.jsonl`.

In production, manual-review tickets would go to a human agent.

### Answering policy questions

I chunked the five policy files (13 chunks total: cancellation 2, plan change 3, recharge/refund 3, retention offers 3, technical support 2), embedded them with all-MiniLM-L6-v2, and stored them in ChromaDB with cosine similarity.

On the 12 answerable policy questions, the correct file was in the top 3 for all 12, and top-1 for all 12. Top-1 similarity for answerable questions ranged 0.334–0.637; for the 4 unanswerable ones it was −0.047–0.304. A simple keyword baseline got 9/12, so the vector search is meaningfully better.

Unanswerable questions (like "Who won the cricket world cup?") get the fallback: "I don't have enough information to answer that."

Saved to `outputs/rag_eval.csv`.

### Retention briefs

For each of the 15 priority subscribers, `build_brief()`:
1. Reads tenure and failed recharges from SQLite
2. Re-scores churn probability with the saved model (checks it matches Part B's value)
3. Works out the risk band (High ≥ 0.40, Medium ≥ 0.20, else Low)
4. Looks up their segment
5. Retrieves the top 3 relevant policy chunks
6. Calls the RETENTION BRIEF prompt and validates the JSON output with Pydantic
7. Checks the recommendation is consistent with policy rules

All 15 briefs pass validation and consistency checks. Saved to `outputs/retention_briefs.jsonl`.

## Limitations

1. Everything uses the offline `mock_llm.py` — I never called a real LLM. The live-mode switch exists but is untested against a real endpoint.
2. Part D needs to download the all-MiniLM-L6-v2 embedding model once (~90 MB with PyTorch). On machines where PyTorch 2.6+ won't install, Chroma's built-in ONNXMiniLM_L6_V2 works instead.
3. The spend model in Part C uses one train/test split, not cross-validation.
4. The revenue-at-risk list uses test subscribers whose churn outcome is already known — it demonstrates the method, it's not a forward-looking test.
5. Part A leaves missing values (age, payment_mode) unfilled on purpose; they're handled inside Part B's pipeline after the split.

## Next steps

- Wire up the live-mode switch to a real endpoint with an environment-variable API key
- Add cross-validation to the spend model
- Handle mixed-intent tickets with multi-label classification
- Turn the retention copilot into a simple batch runner or CLI
