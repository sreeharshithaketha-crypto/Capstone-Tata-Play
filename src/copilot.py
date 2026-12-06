"""src/copilot.py — Retention Copilot: build_brief for at-risk subscribers.

build_brief(subscriber_id) pulls together Parts A, B, C and D to write a
Pydantic-validated retention brief for one subscriber:

  (i)   read tenure_months and n_failed_6m from the Part A SQLite database
  (ii)  rebuild the same feature row Part B used and re-score it with the
        saved model, then check the probability against test_scores.csv
  (iii) derive the risk band (High >= 0.40, Medium >= 0.20, else Low)
  (iv)  read the segment name from Part C
  (v)   retrieve the top 3 policy chunks from the Part D collection
  (vi)  call the RETENTION BRIEF prompt and validate the JSON with Pydantic
  (vii) check the answer against the facts and the retention policy rule
  (viii) return the validated brief

The failed-recharge count uses the same six-month window as features.py
(2025-10-01 to 2026-03-31). If the window here and the window in features.py
drift apart, the facts sent to the model disagree with the features used to
re-score the subscriber.
"""
import os
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, field_validator
from typing import Literal
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from llm_client import call_llm
from features import build_recharge_features, build_model_frame

DB = os.path.join("data", "tataplay.db")
CLEAN = os.path.join("data", "clean")
OUT = os.path.join("outputs")
MODEL_PATH = os.path.join(OUT, "churn_model.joblib")
SEGMENTS_PATH = os.path.join(OUT, "segments.csv")
TEST_SCORES_PATH = os.path.join(OUT, "test_scores.csv")

# Valid policy file names
VALID_POLICY_FILES = {
    "recharge_and_refund_policy.txt",
    "plan_change_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
    "cancellation_policy.txt",
}


# Pydantic model for retention brief validation
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["Low", "Medium", "High"]
    recommended_action: str
    policy_source: str

    @field_validator("policy_source")
    @classmethod
    def policy_source_must_be_real_file(cls, value):
        """Reject placeholder sources or filenames that are not real policies."""
        if value not in VALID_POLICY_FILES:
            raise ValueError(
                f"policy_source {value!r} is not one of {sorted(VALID_POLICY_FILES)}"
            )
        return value


brief_parser = PydanticOutputParser(pydantic_object=RetentionBrief)

# Expected policy actions per risk band / situation
EXPECTED_ACTIONS = {
    ("High", "nf_ge_3"): "auto-renew setup call",
    ("High", "ten_ge_12"): "loyalty discount of 15 percent",
    ("High", "other"): "free add-on pack for 2 months",
    ("other", "any"): "No retention offer applies",
}


def _load_subscriber_row(subscriber_id):
    """Read tenure_months and n_failed_6m from the Part A SQLite database.

    The date filter is the same six-month window used in features.py. SQL
    NULL sums (a subscriber with no recharge rows in the window) become 0.
    """
    conn = sqlite3.connect(DB)
    sub_row = pd.read_sql_query(
        "SELECT subscriber_id, tenure_months FROM subscribers WHERE subscriber_id = ?",
        conn,
        params=(subscriber_id,),
    )
    fail_row = pd.read_sql_query(
        """
        SELECT SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS n_failed_6m
        FROM recharges
        WHERE subscriber_id = ?
          AND recharge_date >= '2025-10-01'
          AND recharge_date <= '2026-03-31'
        """,
        conn,
        params=(subscriber_id,),
    )
    conn.close()

    if sub_row.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in database.")

    tenure = int(sub_row["tenure_months"].iloc[0])
    n_failed_raw = fail_row["n_failed_6m"].iloc[0] if not fail_row.empty else None
    n_failed = 0 if pd.isna(n_failed_raw) else int(n_failed_raw)

    return tenure, n_failed


def _rescore_subscriber(subscriber_id):
    """Build one subscriber's feature row and re-score it with the saved model.

    This uses the same build_recharge_features() as Part B, so the six-month
    counts and recency_days are computed identically. Missing values read
    from SQLite can arrive as Python None; replace them with NaN so the
    pipeline treats them as missing instead of as a new category.
    """
    subs_all = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    sub_row = subs_all[subs_all["subscriber_id"] == subscriber_id]
    if sub_row.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in clean subscribers.")

    feats = build_recharge_features(DB, sub_row)
    X, _ = build_model_frame(sub_row, feats)
    X = X.replace({None: np.nan})

    model = joblib.load(MODEL_PATH)
    prob = float(model.predict_proba(X)[0, 1])
    return prob, X


def _derive_risk_band(probability):
    """High >= 0.40, Medium >= 0.20, else Low."""
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    else:
        return "Low"


def _retrieve_top3_chunks(query, collection):
    """Retrieve the top 3 policy chunks for a query. Returns (sources, texts)."""
    results = collection.query(query_texts=[query], n_results=3)
    sources = [m["source"] for m in results["metadatas"][0]]
    texts = [d for d in results["documents"][0]]
    return sources, texts


def _build_policy_context(sources, texts):
    """Build the POLICY CONTEXT block with [file] headers."""
    context = ""
    for src, txt in zip(sources, texts):
        context += f"[{src}]\n{txt}\n"
    return context


def _expected_action(risk_band, tenure, n_failed):
    """Return the expected policy action text for consistency checking."""
    if risk_band == "High" and n_failed >= 3:
        return EXPECTED_ACTIONS[("High", "nf_ge_3")]
    if risk_band == "High" and tenure >= 12:
        return EXPECTED_ACTIONS[("High", "ten_ge_12")]
    if risk_band == "High":
        return EXPECTED_ACTIONS[("High", "other")]
    return EXPECTED_ACTIONS[("other", "any")]


def _check_consistency(brief, subscriber_id, probability, tenure, n_failed, retrieved_sources=None):
    """Check the validated brief against the facts and the policy rule.

    Returns a list of problems (empty means every check passed).
    """
    problems = []

    # 1. The model must return the subscriber we sent, not a neighbouring one.
    if brief.subscriber_id != subscriber_id:
        problems.append(
            f"subscriber_id mismatch: sent {subscriber_id}, got {brief.subscriber_id}"
        )

    # 2. The returned band must match the probability we computed.
    expected_band = _derive_risk_band(probability)
    if brief.risk_band != expected_band:
        problems.append(
            f"risk_band mismatch: probability {probability:.4f} means "
            f"{expected_band}, got {brief.risk_band}"
        )

    # 3. The source must be one of the five real policy files.
    if brief.policy_source not in VALID_POLICY_FILES:
        problems.append(
            f"policy_source '{brief.policy_source}' is not a real policy file"
        )
    # 3b. ...and it must be one of the policy chunks actually retrieved for
    # this subscriber (a real file that was not retrieved is not grounded).
    if retrieved_sources is not None and brief.policy_source not in retrieved_sources:
        problems.append(
            f"policy_source '{brief.policy_source}' was not among the retrieved "
            f"top-3 chunks {sorted(set(retrieved_sources))}"
        )

    # 4. The recommended action must follow the retention policy rule.
    expected = _expected_action(brief.risk_band, tenure, n_failed)
    if expected not in brief.recommended_action:
        problems.append(
            f"recommended action '{brief.recommended_action[:60]}...' does not match "
            f"expected policy action '{expected}' for band={brief.risk_band}, "
            f"tenure={tenure}, n_failed={n_failed}"
        )

    return problems


def build_brief(subscriber_id, collection=None):
    """Build and validate a retention brief for one subscriber.

    Returns a dict with the facts, the validated brief fields, the number of
    attempts it took and whether all consistency checks passed.
    """
    # (i) Read from SQLite
    tenure, n_failed = _load_subscriber_row(subscriber_id)

    # (ii) Re-score with the saved model and compare with the saved file value
    prob_from_model, _ = _rescore_subscriber(subscriber_id)

    scores_df = pd.read_csv(TEST_SCORES_PATH)
    prob_row = scores_df[scores_df["subscriber_id"] == subscriber_id]
    if prob_row.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in test scores.")
    prob_from_file = float(prob_row["churn_probability"].iloc[0])

    assert abs(prob_from_file - prob_from_model) < 1e-4, (
        f"Probability mismatch: file={prob_from_file:.4f} model={prob_from_model:.4f}"
    )

    # (iii) Derive risk band
    risk_band = _derive_risk_band(prob_from_file)

    # (iv) Read segment
    segments_df = pd.read_csv(SEGMENTS_PATH)
    seg_row = segments_df[segments_df["subscriber_id"] == subscriber_id]
    segment_name = seg_row["segment_name"].iloc[0] if not seg_row.empty else "Unknown"

    # (v) Retrieve top 3 policy chunks
    if collection is None:
        raise ValueError("ChromaDB collection must be provided.")
    query = (
        f"retention offer for a {risk_band} risk subscriber with "
        f"{tenure} months tenure and {n_failed} failed recharges"
    )
    sources, texts = _retrieve_top3_chunks(query, collection)
    policy_context = _build_policy_context(sources, texts)

    # (vi) Call RETENTION BRIEF prompt and validate the JSON with Pydantic.
    # On a validation failure, retry up to 2 times. Each retry sends the
    # rejected reply as an assistant message and a user message that starts
    # with VALIDATION ERROR, then repeats the facts and policy context so the
    # model has the original task in front of it.
    facts_block = "\n".join([
        f"subscriber_id: {subscriber_id}",
        f"risk_band: {risk_band}",
        f"tenure_months: {int(tenure)}",
        f"failed_recharges_6m: {int(n_failed)}",
        f"segment: {segment_name}",
    ])

    brief_system = (
        "RETENTION BRIEF. Reply with one JSON object only. "
        "Use only the policy context provided."
    )

    brief_prompt = ChatPromptTemplate.from_messages([
        ("system", brief_system),
        ("human", "FACTS:\n{facts_block}\n\nPOLICY CONTEXT:\n{policy_context}"),
    ])

    base_messages = brief_prompt.format_messages(
        facts_block=facts_block,
        policy_context=policy_context,
    )
    role_map = {"human": "user", "ai": "assistant", "system": "system"}
    base_dicts = [
        {"role": role_map.get(m.type, m.type), "content": m.content}
        for m in base_messages
    ]

    brief = None
    last_bad_reply = ""
    last_error = ""
    attempts = 0

    for attempt in range(1, 4):
        attempts = attempt
        messages = list(base_dicts)

        if attempt > 1:
            # The one-line error keeps the mock's facts parser from seeing
            # stray "field: value" lines inside a multi-line Pydantic error.
            one_line_error = " ".join(last_error.split())
            messages.append({"role": "assistant", "content": last_bad_reply})
            messages.append({
                "role": "user",
                "content": (
                    f"VALIDATION ERROR: {one_line_error}\n\n"
                    "Correct the JSON object using the same facts and policy context.\n\n"
                    f"FACTS:\n{facts_block}\n\nPOLICY CONTEXT:\n{policy_context}"
                ),
            })

        raw = call_llm(messages)
        try:
            brief = brief_parser.parse(raw)
            break
        except Exception as e:
            last_bad_reply = raw
            last_error = str(e)
            print(
                f"  Brief attempt {attempt} failed for {subscriber_id}: "
                f"{' '.join(last_error.split())[:120]}"
            )

    if brief is None:
        raise RuntimeError(
            f"Failed to build valid brief for {subscriber_id} after {attempts} attempts: "
            f"{last_error}"
        )

    # (vii) Consistency checks
    problems = _check_consistency(
        brief, subscriber_id, prob_from_file, tenure, n_failed,
        retrieved_sources=sources,
    )
    if problems:
        print(f"  Consistency warnings for {subscriber_id}:")
        for p in problems:
            print(f"    - {p}")

    # (viii) Return the facts plus the validated brief
    return {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "recommended_action": brief.recommended_action,
        "policy_source": brief.policy_source,
        "segment": segment_name,
        "tenure_months": int(tenure),
        "failed_recharges_6m": int(n_failed),
        "churn_probability": prob_from_file,
        "attempts": attempts,
        "consistent": not problems,
    }
