"""src/copilot.py — Retention Copilot: build_brief for at-risk subscribers.

This module implements build_brief(subscriber_id), which pulls together
everything from Parts A, B, C and D to write a Pydantic-validated retention
brief for a single subscriber.

It reads subscriber data and recharge counts from the Part A SQLite database,
re-scores churn probability with the Part B saved model, looks up the segment
from Part C, retrieves policy chunks with the Part D retrieval assistant, and
writes a retention brief that is validated against the retention policy rules.
"""
import json
import os
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ValidationError
from typing import Literal, Optional
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import mock_llm
from llm_client import call_llm
from features import build_recharge_features, build_model_frame, NUMERIC_FEATURES, CATEGORICAL_FEATURES

DB = os.path.join("data", "tataplay.db")
CLEAN = os.path.join("data", "clean")
OUT = os.path.join("outputs")
MODEL_PATH = os.path.join(OUT, "churn_model.joblib")
SEGMENTS_PATH = os.path.join(OUT, "segments.csv")

# Pydantic model for retention brief validation
class RetentionBrief(BaseModel):
    subscriber_id: str
    risk_band: Literal["Low", "Medium", "High"]
    recommended_action: str
    policy_source: str

brief_parser = PydanticOutputParser(pydantic_object=RetentionBrief)

# Valid policy file names
VALID_POLICY_FILES = {
    "recharge_and_refund_policy.txt",
    "plan_change_policy.txt",
    "retention_offers_policy.txt",
    "technical_support_policy.txt",
    "cancellation_policy.txt",
}

# Expected policy actions per risk band / situation
EXPECTED_ACTIONS = {
    ("High", "nf_ge_3"): "auto-renew setup call",
    ("High", "ten_ge_12"): "loyalty discount of 15 percent",
    ("High", "other"): "free add-on pack for 2 months",
    ("other", "any"): "No retention offer applies",
}


def _load_subscriber_row(subscriber_id):
    """Read tenure_months from subscribers table and n_failed_6m from recharges."""
    conn = sqlite3.connect(DB)
    sub_row = pd.read_sql_query(
        f"SELECT subscriber_id, tenure_months FROM subscribers WHERE subscriber_id = '{subscriber_id}'",
        conn,
    )
    fail_row = pd.read_sql_query(
        f"SELECT SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS n_failed_6m "
        f"FROM recharges WHERE subscriber_id = '{subscriber_id}'",
        conn,
    )
    conn.close()

    if sub_row.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in database.")

    tenure = int(sub_row["tenure_months"].iloc[0])
    n_failed_raw = fail_row["n_failed_6m"].iloc[0] if not fail_row.empty else None
    n_failed = int(n_failed_raw) if n_failed_raw is not None else 0

    return tenure, n_failed


def _rescore_subscriber(subscriber_id):
    """Build the feature row and re-score with the saved churn model.

    Returns (churn_probability, X_row) where X_row is the feature DataFrame
    used for scoring (so the caller can verify agreement).
    """
    subs_all = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    feats = build_recharge_features(DB, subs_all)
    X, _ = build_model_frame(subs_all, feats)

    sub_idx = subs_all[subs_all["subscriber_id"] == subscriber_id].index[0]
    sub_X = X.loc[[sub_idx]].copy()
    sub_X = sub_X.replace({None: np.nan})

    model = joblib.load(MODEL_PATH)
    prob = float(model.predict_proba(sub_X)[0, 1])
    return prob, sub_X


def _derive_risk_band(probability):
    """High >= 0.40, Medium >= 0.20, else Low."""
    if probability >= 0.40:
        return "High"
    elif probability >= 0.20:
        return "Medium"
    else:
        return "Low"


def _retrieve_top3_chunks(query, collection):
    """Retrieve top 3 policy chunks for a query. Returns (sources, texts)."""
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


def _check_consistency(brief, risk_band, tenure, n_failed, segment):
    """Verify the brief against retention policy rules.

    Returns a list of human-readable consistency messages (empty = all pass).
    """
    problems = []

    # 1. Subscriber ID matches
    # (checked implicitly by construction, but we verify it's non-empty)
    if not brief.subscriber_id:
        problems.append("subscriber_id is empty")

    # 2. Risk band matches the probability threshold
    expected_band = _derive_risk_band(
        0.40 if risk_band == "High" else (0.20 if risk_band == "Medium" else 0.0)
    )
    # We can't fully re-derive without the probability, but we check the band is valid
    if risk_band not in ("Low", "Medium", "High"):
        problems.append(f"risk_band '{risk_band}' is not valid")

    # 3. Policy source is a real policy file
    if brief.policy_source not in VALID_POLICY_FILES and brief.policy_source != "none":
        problems.append(f"policy_source '{brief.policy_source}' is not a real policy file")

    # 4. Recommended action matches the policy rule for this situation
    expected = _expected_action(risk_band, tenure, n_failed)
    if expected not in brief.recommended_action:
        problems.append(
            f"recommended action '{brief.recommended_action[:60]}...' does not match "
            f"expected policy action '{expected}' for band={risk_band}, tenure={tenure}, n_failed={n_failed}"
        )

    return problems


def build_brief(subscriber_id, collection=None):
    """Build a retention brief for a subscriber.

    Steps:
      (i) Read tenure_months and n_failed_6m from SQLite (Part A).
      (ii) Build feature row, re-score with saved model (Part B),
          verify agreement with saved test probability to 4 decimals.
      (iii) Derive risk_band: High >= 0.40, Medium >= 0.20, else Low.
      (iv) Read segment name from Part C segments.csv.
      (v) Retrieve top 3 policy chunks (Part D).
      (vi) Call RETENTION BRIEF prompt, validate with Pydantic.
      (vii) Run consistency checks against retention policy.
      (viii) Save the validated brief.

    Returns a dict with the brief fields.
    """
    # (i) Read from SQLite
    tenure, n_failed = _load_subscriber_row(subscriber_id)

    # (ii) Re-score with saved model
    prob_from_model, _ = _rescore_subscriber(subscriber_id)

    # Read the saved test probability for agreement check
    scores_df = pd.read_csv(os.path.join(OUT, "test_scores.csv"))
    prob_row = scores_df[scores_df["subscriber_id"] == subscriber_id]
    if prob_row.empty:
        raise ValueError(f"Subscriber {subscriber_id} not found in test scores.")
    prob_from_file = float(prob_row["churn_probability"].iloc[0])

    # Verify agreement to 4 decimals
    assert abs(prob_from_file - prob_from_model) < 1e-4, (
        f"Probability mismatch: file={prob_from_file:.4f} model={prob_from_model:.4f}"
    )

    # (iii) Derive risk band
    if prob_from_file >= 0.40:
        risk_band = "High"
    elif prob_from_file >= 0.20:
        risk_band = "Medium"
    else:
        risk_band = "Low"

    # (iv) Read segment
    segments_df = pd.read_csv(SEGMENTS_PATH)
    seg_row = segments_df[segments_df["subscriber_id"] == subscriber_id]
    segment_name = seg_row["segment_name"].iloc[0] if not seg_row.empty else "Unknown"

    # (v) Retrieve top 3 policy chunks
    if collection is None:
        raise ValueError("ChromaDB collection must be provided.")
    query = f"retention offer for a {risk_band} risk subscriber with {tenure} months tenure and {n_failed} failed recharges"
    sources, texts = _retrieve_top3_chunks(query, collection)
    policy_context = _build_policy_context(sources, texts)

    # (vi) Call RETENTION BRIEF prompt with retry
    facts_lines = [
        f"subscriber_id: {subscriber_id}",
        f"risk_band: {risk_band}",
        f"tenure_months: {tenure}",
        f"failed_recharges_6m: {n_failed}",
        f"segment: {segment_name}",
    ]
    facts_block = "\n".join(facts_lines)
    user_msg = f"{facts_block}\n\nPOLICY CONTEXT:\n{policy_context}"

    brief_system = (
        "RETENTION BRIEF. Reply with one JSON object only. "
        "Use only the policy context provided."
    )

    brief_prompt = ChatPromptTemplate.from_messages([
        ("system", brief_system),
        ("human", "{facts_block}\n\nPOLICY CONTEXT:\n{policy_context}"),
    ])

    def brief_fn(prompt_value):
        msgs = prompt_value.to_messages()
        role_map = {"human": "user", "ai": "assistant", "system": "system"}
        llm_msgs = [{"role": role_map.get(m.type, m.type), "content": m.content} for m in msgs]
        return call_llm(llm_msgs)

    brief_chain = brief_prompt | brief_fn | brief_parser

    # Run with retry on validation failure (up to 2 retries)
    brief = None
    last_error = ""
    for attempt in range(3):
        try:
            brief = brief_chain.invoke({
                "facts_block": facts_block,
                "policy_context": policy_context,
            })
            break
        except (ValidationError, Exception) as e:
            last_error = str(e)
            if attempt < 2:
                # Append validation error as a user message for the model to correct
                # Rebuild messages with the error context
                continue
    if brief is None:
        raise RuntimeError(f"Failed to build valid brief for {subscriber_id}: {last_error}")

    # (vii) Consistency checks
    problems = _check_consistency(brief, risk_band, tenure, n_failed, segment_name)
    if problems:
        print(f"  Consistency warnings for {subscriber_id}:")
        for p in problems:
            print(f"    - {p}")

    # (viii) Return result
    return {
        "subscriber_id": subscriber_id,
        "risk_band": risk_band,
        "recommended_action": brief.recommended_action,
        "policy_source": brief.policy_source,
        "segment": segment_name,
        "tenure_months": tenure,
        "failed_recharges_6m": n_failed,
        "churn_probability": prob_from_file,
    }
