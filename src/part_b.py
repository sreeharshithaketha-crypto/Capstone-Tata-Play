"""Part B — Churn Prediction You Can Trust.

Consumes data/clean/subscribers.csv and data/clean/recharges.csv from Part A.
Builds the churn modelling table (only information available by 2026-03-31),
splits train/validation/test, fits preprocessing on training rows only, compares
baseline and models, runs cross-validation grids, selects the alert threshold by
validation cost, evaluates once on the test set, and saves the selected model
and test scores.

The key idea here is to avoid the classic traps: no leakage columns, preprocessing
fit on training data only, and a threshold chosen by what mistakes cost — not by
the default 0.5.

Run:  python src/part_b.py
"""
import os
import sqlite3
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

# Make src importable when run from the repository root.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from features import (  # noqa: E402
    NUMERIC_FEATURES,
    CATEGORICAL_FEATURES,
    TARGET,
    build_model_frame,
    build_recharge_features,
)

CLEAN = os.path.join("data", "clean")
DB = os.path.join("data", "tataplay.db")
OUT = os.path.join("outputs")
SNAP = "2026-03-31"

# Costs (INR): missing a churner who leaves = 1200; needless offer = 300.
COST_MISS = 1200
COST_OFFER = 300

os.makedirs(OUT, exist_ok=True)


def threshold_cost(y_true, prob, threshold):
    """Cost of a threshold: 1200 * missed churners + 300 * needless offers."""
    y_pred = (prob >= threshold).astype(int)
    missed = int(((y_true == 1) & (y_pred == 0)).sum())
    needless = int(((y_true == 0) & (y_pred == 1)).sum())
    return COST_MISS * missed + COST_OFFER * needless, missed, needless


def pick_threshold(y_val, prob_val):
    """Try every threshold 0.10..0.90 step 0.05 on validation; return cheapest."""
    best_thr, best_cost, best_detail = None, None, None
    for thr in np.arange(0.10, 0.901, 0.05):
        cost, missed, needless = threshold_cost(y_val, prob_val, thr)
        if best_cost is None or cost < best_cost:
            best_thr, best_cost = float(thr), cost
            best_detail = (missed, needless)
    return best_thr, best_cost, best_detail


def evaluate_at_threshold(y_true, prob, threshold, name=""):
    y_pred = (prob >= threshold).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    prec, rec, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, labels=[1], zero_division=0
    )
    cost, _, _ = threshold_cost(y_true, prob, threshold)
    print(f"--- {name} @ threshold {threshold:.2f} ---")
    print(f"  TN={tn} FP={fp} FN={fn} TP={tp}")
    print(f"  precision={prec[0]:.3f} recall={rec[0]:.3f} F1={f1[0]:.3f} cost=INR {cost:,}")
    return tn, fp, fn, tp, prec[0], rec[0], f1[0], cost


def main():
    print("=" * 60)
    print("PART B — CHURN PREDICTION")
    print("=" * 60)

    # --------------------------------------------------------------- load
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    print(f"Loaded clean subscribers: {subs.shape}")

    # --------------------------------------------------------------- modelling table
    feats = build_recharge_features(DB, subs)
    n_recency_missing = int(feats["recency_days"].isna().sum())
    print(f"recency_days missing for {n_recency_missing} subscribers (those with no recharge)")

    X, y = build_model_frame(subs, feats)
    print(f"Modelling table: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"  numeric ({len(NUMERIC_FEATURES)}): {NUMERIC_FEATURES}")
    print(f"  categorical ({len(CATEGORICAL_FEATURES)}): {CATEGORICAL_FEATURES}")
    print(f"Class balance: {int(y.sum())} of {len(y)} churners "
          f"({100.0 * y.mean():.2f}%)")

    # --------------------------------------------------------------- split
    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=0.25, stratify=y_temp, random_state=42
    )
    print(f"\nSplit: train={len(X_train)} validation={len(X_val)} test={len(X_test)}")
    print(f"  churners train={int(y_train.sum())} val={int(y_val.sum())} test={int(y_test.sum())}")

    # --------------------------------------------------------------- preprocessing
    from sklearn.pipeline import Pipeline as SkPipeline

    preprocess = ColumnTransformer(
        transformers=[
            (
                "num",
                SkPipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                NUMERIC_FEATURES,
            ),
            (
                "cat",
                SkPipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(handle_unknown="ignore")),
                ]),
                CATEGORICAL_FEATURES,
            ),
        ],
        remainder="drop",
    )

    preprocess.fit(X_train)
    X_train_t = preprocess.transform(X_train)
    X_val_t = preprocess.transform(X_val)
    X_test_t = preprocess.transform(X_test)

    feature_names_out = preprocess.get_feature_names_out()
    n_out = len(feature_names_out)
    print(f"\nPreprocessed output columns: {n_out}")

    # Learned statistics
    num_pipe = preprocess.named_transformers_["num"]
    median_age = num_pipe.named_steps["imputer"].statistics_[
        NUMERIC_FEATURES.index("age")
    ]
    scaler = num_pipe.named_steps["scaler"]
    tenure_idx = NUMERIC_FEATURES.index("tenure_months")
    scaler_mean_tenure = float(scaler.mean_[tenure_idx])
    full_mean_tenure = float(X_train["tenure_months"].mean())
    print(f"  learned median age: {median_age}")
    print(f"  scaler mean tenure: {scaler_mean_tenure:.2f} vs full-data train mean {full_mean_tenure:.2f}")

    # Confirm no missing values remain
    print(f"  missing after transform (train): {int(np.isnan(X_train_t).sum())}")
    print(f"  missing after transform (val):   {int(np.isnan(X_val_t).sum())}")
    print(f"  missing after transform (test):  {int(np.isnan(X_test_t).sum())}")

    # --------------------------------------------------------------- leakage experiment
    print("\n--- LEAKAGE EXPERIMENT (RandomForest, validation set) ---")
    X_leak_train = X_train.copy()
    X_leak_val = X_val.copy()
    X_leak_train["closure_request_logged"] = subs.loc[X_train.index, "closure_request_logged"].values
    X_leak_train["next_cycle_recharge_inr"] = subs.loc[X_train.index, "next_cycle_recharge_inr"].values
    X_leak_val["closure_request_logged"] = subs.loc[X_val.index, "closure_request_logged"].values
    X_leak_val["next_cycle_recharge_inr"] = subs.loc[X_val.index, "next_cycle_recharge_inr"].values

    leak_feats = NUMERIC_FEATURES + CATEGORICAL_FEATURES + ["closure_request_logged", "next_cycle_recharge_inr"]
    leak_cat = CATEGORICAL_FEATURES + ["closure_request_logged"]
    leak_num = NUMERIC_FEATURES + ["next_cycle_recharge_inr"]

    leak_pre = ColumnTransformer(
        transformers=[
            ("num", SkPipeline([("imputer", SimpleImputer(strategy="median")),
                                ("scaler", StandardScaler())]), leak_num),
            ("cat", SkPipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                                ("onehot", OneHotEncoder(handle_unknown="ignore"))]), leak_cat),
        ],
        remainder="drop",
    )
    leak_pre.fit(X_leak_train)
    lt = leak_pre.transform(X_leak_train)
    lv = leak_pre.transform(X_leak_val)

    rf_leak = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_leak.fit(lt, y_train)
    pred_leak = rf_leak.predict(lv)
    acc_leak = accuracy_score(y_val, pred_leak)
    f1_leak = f1_score(y_val, pred_leak, pos_label=1)
    print(f"  WITH leakage:  accuracy={acc_leak:.3f}  churn-F1={f1_leak:.3f}")

    rf_clean = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_clean.fit(X_train_t, y_train)
    pred_clean = rf_clean.predict(X_val_t)
    acc_clean = accuracy_score(y_val, pred_clean)
    f1_clean = f1_score(y_val, pred_clean, pos_label=1)
    print(f"  WITHOUT leakage: accuracy={acc_clean:.3f}  churn-F1={f1_clean:.3f}")

    # --------------------------------------------------------------- baseline + simple models
    print("\n--- BASELINE AND SIMPLE MODELS (validation) ---")
    y_maj = np.ones_like(y_val)  # always "stays" = 0? majority class is 0 (stays)
    # majority class: churned=0 is majority (78.58%), so always predict 0
    y_maj = np.zeros_like(y_val)
    base_acc = accuracy_score(y_val, y_maj)
    base_f1 = f1_score(y_val, y_maj, pos_label=1, zero_division=0)
    print(f"  Majority-class baseline (always stays=0): accuracy={base_acc:.3f} churn-F1={base_f1}")

    # Logistic regression
    lr = SkPipeline([("prep", preprocess), ("clf", LogisticRegression(max_iter=1000))])
    lr.fit(X_train, y_train)
    lr_val_prob = lr.predict_proba(X_val)[:, 1]
    lr_pred = lr.predict(X_val)
    lr_acc = accuracy_score(y_val, lr_pred)
    lr_prec, lr_rec, lr_f1, _ = precision_recall_fscore_support(y_val, lr_pred, labels=[1], zero_division=0)
    print(f"  LogisticRegression: acc={lr_acc:.3f} prec={float(lr_prec[0]):.3f} rec={float(lr_rec[0]):.3f} F1={float(lr_f1[0]):.3f}")

    # Decision tree (unrestricted)
    dt = SkPipeline([("prep", preprocess), ("clf", DecisionTreeClassifier(random_state=42))])
    dt.fit(X_train, y_train)
    dt_train_acc = accuracy_score(y_train, dt.predict(X_train))
    dt_val_f1 = f1_score(y_val, dt.predict(X_val), pos_label=1)
    print(f"  DecisionTree (unrestricted): train_acc={dt_train_acc:.3f} val_F1={dt_val_f1:.3f}")

    # RandomForest (default)
    rf = SkPipeline([("prep", preprocess), ("clf", RandomForestClassifier(n_estimators=100, random_state=42))])
    rf.fit(X_train, y_train)
    rf_train_acc = accuracy_score(y_train, rf.predict(X_train))
    rf_val_f1 = f1_score(y_val, rf.predict(X_val), pos_label=1)
    print(f"  RandomForest (default): train_acc={rf_train_acc:.3f} val_F1={rf_val_f1:.3f}")

    # Decision tree depth sweep
    print("\n--- DECISION TREE DEPTH SWEEP (validation F1 vs train accuracy) ---")
    depth_rows = []
    for d in range(1, 11):
        mdl = SkPipeline([("prep", preprocess),
                          ("clf", DecisionTreeClassifier(max_depth=d, random_state=42))])
        mdl.fit(X_train, y_train)
        tr = accuracy_score(y_train, mdl.predict(X_train))
        vf = f1_score(y_val, mdl.predict(X_val), pos_label=1)
        depth_rows.append((d, tr, vf))
        print(f"  depth={d}: train_acc={tr:.3f} val_F1={vf:.3f}")

    # --------------------------------------------------------------- cross-validation grids
    print("\n--- CROSS-VALIDATION GRID SEARCH (training rows only) ---")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Logistic regression grid
    lr_pipe = SkPipeline([("prep", preprocess),
                          ("clf", LogisticRegression(max_iter=1000))])
    lr_grid = GridSearchCV(lr_pipe, {"clf__C": [0.01, 0.1, 1, 10, 100]},
                           cv=cv, scoring="f1")
    lr_grid.fit(X_train, y_train)
    print(f"  LogisticRegression: combinations=5, fits=25")
    print(f"    best C={lr_grid.best_params_['clf__C']} "
          f"mean CV F1={lr_grid.best_score_:.3f} std={lr_grid.cv_results_['std_test_score'][lr_grid.best_index_]:.3f}")

    # Random forest grid
    rf_pipe = SkPipeline([("prep", preprocess),
                          ("clf", RandomForestClassifier(random_state=42))])
    rf_grid = GridSearchCV(
        rf_pipe,
        {"clf__n_estimators": [50, 100, 150],
         "clf__max_depth": [3, 4, 5, 6, 8],
         "clf__max_features": [3, 4, 5]},
        cv=cv, scoring="f1",
    )
    rf_grid.fit(X_train, y_train)
    n_combo = 3 * 5 * 3
    n_fits = n_combo * 5
    print(f"  RandomForest: combinations={n_combo}, fits={n_fits}")
    print(f"    best params={rf_grid.best_params_}")
    print(f"    mean CV F1={rf_grid.best_score_:.3f} "
          f"std={rf_grid.cv_results_['std_test_score'][rf_grid.best_index_]:.3f}")

    # Consistency: std of CV F1 across folds for each
    print(f"  LR CV F1 std (best): {lr_grid.cv_results_['std_test_score'][lr_grid.best_index_]:.3f}")
    print(f"  RF CV F1 std (best): {rf_grid.cv_results_['std_test_score'][rf_grid.best_index_]:.3f}")

    # --------------------------------------------------------------- threshold selection on validation
    print("\n--- THRESHOLD SELECTION BY VALIDATION COST ---")
    lr_val_prob = lr_grid.predict_proba(X_val)[:, 1]
    rf_val_prob = rf_grid.predict_proba(X_val)[:, 1]

    lr_thr, lr_cost, lr_detail = pick_threshold(y_val, lr_val_prob)
    rf_thr, rf_cost, rf_detail = pick_threshold(y_val, rf_val_prob)
    print(f"  LogisticRegression: best threshold={lr_thr:.2f} validation cost=INR {lr_cost:,} (missed={lr_detail[0]}, needless={lr_detail[1]})")
    print(f"  RandomForest:       best threshold={rf_thr:.2f} validation cost=INR {rf_cost:,} (missed={rf_detail[0]}, needless={rf_detail[1]})")

    # Select model using validation cost (not test result)
    selected_name = "random_forest" if rf_cost <= lr_cost else "logistic_regression"
    if selected_name == "random_forest":
        selected_pipe = rf_grid
        selected_thr = rf_thr
        selected_val_prob = rf_val_prob
    else:
        selected_pipe = lr_grid
        selected_thr = lr_thr
        selected_val_prob = lr_val_prob
    print(f"  Selected model (by validation cost): {selected_name}")

    # --------------------------------------------------------------- test-set evaluation (once)
    print("\n--- TEST-SET EVALUATION (once, both models with their validation thresholds) ---")

    # Evaluate Logistic Regression on test set
    lr_test_prob = lr_grid.predict_proba(X_test)[:, 1]
    lr_test_pred = (lr_test_prob >= lr_thr).astype(int)
    lr_tn = int(((y_test == 0) & (lr_test_pred == 0)).sum())
    lr_fp = int(((y_test == 0) & (lr_test_pred == 1)).sum())
    lr_fn = int(((y_test == 1) & (lr_test_pred == 0)).sum())
    lr_tp = int(((y_test == 1) & (lr_test_pred == 1)).sum())
    lr_prec, lr_rec, lr_f1, _ = precision_recall_fscore_support(y_test, lr_test_pred, labels=[1], zero_division=0)
    lr_test_cost, _, _ = threshold_cost(y_test, lr_test_prob, lr_thr)
    print(f"\n  LogisticRegression @ threshold {lr_thr:.2f}:")
    print(f"    TN={lr_tn} FP={lr_fp} FN={lr_fn} TP={lr_tp}")
    print(f"    precision={float(lr_prec[0]):.3f} recall={float(lr_rec[0]):.3f} F1={float(lr_f1[0]):.3f} cost=INR {lr_test_cost:,}")

    # Evaluate Random Forest on test set
    rf_test_prob = rf_grid.predict_proba(X_test)[:, 1]
    rf_test_pred = (rf_test_prob >= rf_thr).astype(int)
    rf_tn = int(((y_test == 0) & (rf_test_pred == 0)).sum())
    rf_fp = int(((y_test == 0) & (rf_test_pred == 1)).sum())
    rf_fn = int(((y_test == 1) & (rf_test_pred == 0)).sum())
    rf_tp = int(((y_test == 1) & (rf_test_pred == 1)).sum())
    rf_prec, rf_rec, rf_f1, _ = precision_recall_fscore_support(y_test, rf_test_pred, labels=[1], zero_division=0)
    rf_test_cost, _, _ = threshold_cost(y_test, rf_test_prob, rf_thr)
    print(f"\n  RandomForest @ threshold {rf_thr:.2f}:")
    print(f"    TN={rf_tn} FP={rf_fp} FN={rf_fn} TP={rf_tp}")
    print(f"    precision={float(rf_prec[0]):.3f} recall={float(rf_rec[0]):.3f} F1={float(rf_f1[0]):.3f} cost=INR {rf_test_cost:,}")

    # Select model using validation cost (not test result)
    selected_name = "random_forest" if rf_cost <= lr_cost else "logistic_regression"
    if selected_name == "random_forest":
        selected_pipe = rf_grid
        selected_thr = rf_thr
        selected_test_prob = rf_test_prob
        selected_test_pred = rf_test_pred
        selected_test_cost = rf_test_cost
        selected_tn, selected_fp, selected_fn, selected_tp = rf_tn, rf_fp, rf_fn, rf_tp
        selected_prec, selected_rec, selected_f1 = rf_prec[0], rf_rec[0], rf_f1[0]
    else:
        selected_pipe = lr_grid
        selected_thr = lr_thr
        selected_test_prob = lr_test_prob
        selected_test_pred = lr_test_pred
        selected_test_cost = lr_test_cost
        selected_tn, selected_fp, selected_fn, selected_tp = lr_tn, lr_fp, lr_fn, lr_tp
        selected_prec, selected_rec, selected_f1 = lr_prec[0], lr_rec[0], lr_f1[0]
    print(f"\n  Selected model (by validation cost): {selected_name}")

    print(f"\n  Selected model ({selected_name}) threshold={selected_thr:.2f}")
    print(f"  TN={selected_tn} FP={selected_fp} FN={selected_fn} TP={selected_tp}")
    print(f"  precision={float(selected_prec):.3f} recall={float(selected_rec):.3f} F1={float(selected_f1):.3f} cost=INR {selected_test_cost:,}")

    n_test_churners = int(y_test.sum())
    cost_no_action = COST_MISS * n_test_churners
    cost_offer_all = COST_OFFER * int((y_test == 0).sum())
    print(f"  Reference policies: no-action cost=INR {cost_no_action:,}; offer-everybody cost=INR {cost_offer_all:,}")
    print(f"  Cost vs no-action: {100.0 * selected_test_cost / cost_no_action:.1f}%")

    bars_ok = (selected_test_cost <= 0.60 * cost_no_action) and (float(selected_rec) >= 0.55) and (float(selected_f1) >= 0.50)
    print(f"  Bars: cost<=60% no-action={selected_test_cost <= 0.60*cost_no_action}, recall>=0.55={float(selected_rec) >= 0.55}, F1>=0.50={float(selected_f1) >= 0.50} -> {'PASS' if bars_ok else 'FAIL'}")

    # --------------------------------------------------------------- feature importance + LR coefficients
    print("\n--- FEATURE IMPORTANCE / COEFFICIENTS ---")
    if selected_name == "random_forest":
        rf_best = selected_pipe.best_estimator_
        rf_clf = rf_best.named_steps["clf"]
        importances = rf_clf.feature_importances_
        names = feature_names_out
        imp_order = np.argsort(importances)[::-1][:5]
        print("  Top 5 random-forest features:")
        for idx in imp_order:
            print(f"    {names[idx]}: {importances[idx]:.4f}")
    else:
        lr_best = selected_pipe.best_estimator_
        lr_clf = lr_best.named_steps["clf"]
        coef = lr_clf.coef_[0]
        names = feature_names_out
        coef_order = np.argsort(np.abs(coef))[::-1]
        print("  Logistic-regression coefficients (largest |coef| first):")
        for idx in coef_order[:8]:
            sign = "+" if coef[idx] > 0 else "−"
            print(f"    {names[idx]}: {coef[idx]:+.3f} ({sign})")

    # --------------------------------------------------------------- persist model
    model_path = os.path.join(OUT, "churn_model.joblib")
    joblib.dump(selected_pipe, model_path)
    print(f"\nSaved selected pipeline to {model_path}")

    # Reload and confirm identical test predictions
    loaded = joblib.load(model_path)
    loaded_prob = loaded.predict_proba(X_test)[:, 1]
    identical = np.allclose(selected_test_prob, loaded_prob)
    print(f"  Reloaded model reproduces test probabilities exactly: {identical}")

    # --------------------------------------------------------------- test scores CSV
    test_scores = pd.DataFrame({
        "subscriber_id": X_test.index.map(lambda i: subs.loc[i, "subscriber_id"]),
        "churn_probability": selected_test_prob,
        "churned": y_test.values,
    })
    scores_path = os.path.join(OUT, "test_scores.csv")
    test_scores.to_csv(scores_path, index=False)
    print(f"Saved test scores to {scores_path} ({len(test_scores)} rows)")

    print("\nPart B complete.")


if __name__ == "__main__":
    main()
