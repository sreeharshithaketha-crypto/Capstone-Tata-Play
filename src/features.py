"""Shared feature building for the churn model.

Used by Part B (training) and by Part D's copilot.py (re-scoring).
I put this in a shared file so both parts compute the recharge features
exactly the same way — no risk of Part B and Part D disagreeing about
what a subscriber's features are.

Computes, per subscriber, three recharge features as of the snapshot date
2026-03-31 from the clean recharges table:

    n_success_6m  - number of successful recharges
    n_failed_6m   - number of failed recharges
    recency_days  - days from 2026-03-31 to the last successful recharge
                    (missing / NaN when there is none)

Subscribers with no recharge rows get 0 for both counts.
"""
import os
import sqlite3

import numpy as np
import pandas as pd

SNAP = "2026-03-31"

NUMERIC_FEATURES = [
    "tenure_months", "age", "add_on_count", "monthly_recharge_inr",
    "hours_watched_per_week", "hd_hours_per_week", "sports_hours_per_week",
    "channels_watched", "support_calls_90d", "n_success_6m", "n_failed_6m",
    "recency_days",
]
CATEGORICAL_FEATURES = ["city", "plan_id", "payment_mode", "auto_renew"]
TARGET = "churned"
SNAP_DATE = pd.Timestamp("2026-03-31")


def build_recharge_features(db_path, subscribers_df):
    """Return a DataFrame with subscriber_id plus the three recharge features.

    Reads successful/failed recharges from the SQLite database (Part A clean
    data). SQL NULL sums are treated as 0, exactly as in Part B.
    """
    conn = sqlite3.connect(db_path)
    q = """
        SELECT
            subscriber_id,
            SUM(CASE WHEN status = 'success' THEN 1 ELSE 0 END) AS n_success_6m,
            SUM(CASE WHEN status = 'failed' THEN 1 ELSE 0 END) AS n_failed_6m,
            MAX(CASE WHEN status = 'success' THEN recharge_date END) AS last_success
        FROM recharges
        WHERE recharge_date >= date('2026-03-31', '-6 months')
          AND recharge_date <= '2026-03-31'
        GROUP BY subscriber_id
    """
    agg = pd.read_sql_query(q, conn)
    conn.close()

    agg["last_success"] = pd.to_datetime(agg["last_success"])
    agg["recency_days"] = (SNAP_DATE - agg["last_success"]).dt.days

    out = subscribers_df[["subscriber_id"]].merge(agg, on="subscriber_id", how="left")
    # Subscribers with no recharge rows get 0 for both counts; recency stays NaN.
    out["n_success_6m"] = out["n_success_6m"].fillna(0).astype(int)
    out["n_failed_6m"] = out["n_failed_6m"].fillna(0).astype(int)
    out = out.drop(columns=["last_success"])
    return out


def build_model_frame(subscribers_df, recharge_feats_df):
    """Join subscriber attributes with recharge features and the target.

    Leakage columns closure_request_logged and next_cycle_recharge_inr are
    NOT included — they are not known at prediction time.
    """
    df = subscribers_df.merge(recharge_feats_df, on="subscriber_id", how="left")
    feature_cols = NUMERIC_FEATURES + CATEGORICAL_FEATURES
    X = df[feature_cols].copy()
    y = df[TARGET].astype(int).copy()
    return X, y
