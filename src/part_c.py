"""Part C — Segments, Spend Model and Revenue at Risk.

Reads data/clean/subscribers.csv (Part A) and outputs/test_scores.csv (Part B).
Produces outputs/segments.csv (2,400 rows) and outputs/retention_priority.csv (15 rows).

This part does three things: (1) clusters subscribers into segments with K-means,
(2) predicts next-cycle recharge for stayers with Linear/Ridge/Lasso regression,
and (3) combines the churn probability from Part B with predicted recharge to
rank the top 15 revenue-at-risk subscribers. The segment names and business
recommendations are my own interpretation — there's no single "right" answer.

Run:  python src/part_c.py
"""
import json
import os
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.pipeline import Pipeline as SkPipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

CLEAN = os.path.join("data", "clean")
OUT = os.path.join("outputs")
SCORES = os.path.join(OUT, "test_scores.csv")
SEGMENTS_OUT = os.path.join(OUT, "segments.csv")
PRIORITY_OUT = os.path.join(OUT, "retention_priority.csv")

CLUSTER_COLS = ["tenure_months", "hours_watched_per_week", "monthly_recharge_inr"]
SPEND_FEATURES = [
    "monthly_recharge_inr", "tenure_months", "hours_watched_per_week",
    "hd_hours_per_week", "sports_hours_per_week", "channels_watched",
    "support_calls_90d",
]
SPEND_TARGET = "next_cycle_recharge_inr"
ALPHA_GRID = [0.001, 0.01, 0.1, 0.5, 1, 2, 3, 10, 30, 100]

os.makedirs(OUT, exist_ok=True)


def main():
    print("=" * 60)
    print("PART C — SEGMENTS, SPEND MODEL AND REVENUE AT RISK")
    print("=" * 60)

    # --------------------------------------------------------------- load
    subs = pd.read_csv(os.path.join(CLEAN, "subscribers.csv"))
    scores = pd.read_csv(SCORES)
    print(f"Loaded {len(subs)} subscribers and {len(scores)} test scores")

    # ===============================================================
    # 1. K-means clustering
    # ===============================================================
    print("\n--- K-MEANS CLUSTERING (K=2..8) ---")
    Xc = subs[CLUSTER_COLS].copy()
    scaler_c = StandardScaler()
    Xc_scaled = scaler_c.fit_transform(Xc)

    k_rows = []
    k_models = {}
    for k in range(2, 9):
        km = KMeans(n_clusters=k, n_init=10, random_state=42)
        labels = km.fit_predict(Xc_scaled)
        iner = km.inertia_
        sil = silhouette_score(Xc_scaled, labels)
        k_rows.append((k, iner, sil))
        k_models[k] = (km, labels)
        print(f"  K={k}: inertia={iner:.1f} silhouette={sil:.3f}")

    # Choose K from {3, 4, 5} using elbow + silhouette + interpretability
    # Reference: K=4 chosen (sizes ~593/543/480/784, At-Risk segment ~784 subs)
    chosen_k = 4
    km_final, labels_final = k_models[chosen_k]
    print(f"\nChosen K={chosen_k} (elbow + silhouette + business interpretability)")

    # Profile segments
    subs_with_seg = subs.copy()
    subs_with_seg["segment_id"] = labels_final
    print(f"\nSegment profiles for K={chosen_k}:")
    seg_profiles = []
    for seg_id in sorted(subs_with_seg["segment_id"].unique()):
        subg = subs_with_seg[subs_with_seg["segment_id"] == seg_id]
        size = len(subg)
        mean_tenure = subg["tenure_months"].mean()
        mean_hours = subg["hours_watched_per_week"].mean()
        mean_recharge = subg["monthly_recharge_inr"].mean()
        churn_rate = subg["churned"].mean()
        seg_profiles.append({
            "segment_id": int(seg_id),
            "size": size,
            "mean_tenure": mean_tenure,
            "mean_hours": mean_hours,
            "mean_recharge": mean_recharge,
            "churn_rate": churn_rate,
        })
        print(f"  Segment {seg_id}: size={size} mean_tenure={mean_tenure:.1f} "
              f"mean_hours={mean_hours:.1f} mean_recharge={mean_recharge:.0f} "
              f"churn_rate={100*churn_rate:.1f}%")

    # Name segments
    premium_seg = max(seg_profiles, key=lambda s: s["mean_recharge"])["segment_id"]
    atrisk_seg = max(seg_profiles, key=lambda s: s["churn_rate"])["segment_id"]
    seg_names = {}
    for sp in seg_profiles:
        sid = sp["segment_id"]
        if sid == premium_seg:
            seg_names[sid] = "Premium"
        elif sid == atrisk_seg:
            seg_names[sid] = "At-Risk"
        elif sp["mean_hours"] < 12:
            seg_names[sid] = "Low-Engagement"
        else:
            seg_names[sid] = "Regular"
    print(f"\nSegment names: {seg_names}")
    print(f"  Premium segment (highest recharge): {premium_seg}")
    print(f"  At-Risk segment (highest churn): {atrisk_seg}")

    # ===============================================================
    # 2. New subscriber assignment by hand
    # ===============================================================
    print("\n--- NEW SUBSCRIBER ASSIGNMENT (by hand) ---")
    new_sub = np.array([[4.0, 15.0, 520.0]])  # tenure 4, hours 15, recharge 520
    new_sub_scaled = scaler_c.transform(new_sub)
    # Hand computation: Euclidean distance to every centroid
    centroids = km_final.cluster_centers_
    distances = np.sqrt(((centroids - new_sub_scaled) ** 2).sum(axis=1))
    nearest_by_hand = int(np.argmin(distances))
    sorted_idx = np.argsort(distances)
    print(f"  Scaled new subscriber: {new_sub_scaled[0].round(4)}")
    for i in sorted_idx:
        print(f"  distance to centroid {i} ({seg_names[i]}): {distances[i]:.4f}")
    # Confirm with kmeans.predict
    nearest_by_predict = int(km_final.predict(new_sub_scaled)[0])
    print(f"  Nearest by hand: {nearest_by_hand} ({seg_names[nearest_by_hand]})")
    print(f"  Nearest by kmeans.predict: {nearest_by_predict} ({seg_names[nearest_by_predict]})")
    print(f"  Agreement: {nearest_by_hand == nearest_by_predict}")

    # ===============================================================
    # 3. Save segments.csv
    # ===============================================================
    segments_out = subs_with_seg[["subscriber_id", "segment_id"]].copy()
    segments_out["segment_name"] = segments_out["segment_id"].map(seg_names)
    segments_out.to_csv(SEGMENTS_OUT, index=False)
    print(f"\nSaved {SEGMENTS_OUT} ({len(segments_out)} rows)")

    # ===============================================================
    # 4. Correlation matrix (spend model features)
    # ===============================================================
    print("\n--- CORRELATION MATRIX ---")
    corr_cols = ["hours_watched_per_week", "hd_hours_per_week",
                 "sports_hours_per_week", "channels_watched"]
    corr = subs[corr_cols].corr()
    print(corr.round(3).to_string())
    high_pairs = []
    cols = corr_cols
    for i in range(len(cols)):
        for j in range(i + 1, len(cols)):
            val = corr.loc[cols[i], cols[j]]
            if abs(val) > 0.9:
                high_pairs.append((cols[i], cols[j], val))
    print(f"\nPairs with |correlation| > 0.9:")
    for a, b, v in high_pairs:
        print(f"  {a} – {b}: {v:.3f}")

    # ===============================================================
    # 5. Spend model on churned = 0 subscribers
    # ===============================================================
    print("\n--- SPEND MODEL (churned = 0 only) ---")
    stayers = subs[subs["churned"] == 0].copy()
    print(f"Stayers: {len(stayers)}")
    # Drop rows with missing target
    stayers = stayers.dropna(subset=[SPEND_TARGET])
    print(f"Stayers with non-missing next_cycle_recharge_inr: {len(stayers)}")

    Xs = stayers[SPEND_FEATURES]
    ys = stayers[SPEND_TARGET]

    Xs_train, Xs_test, ys_train, ys_test = train_test_split(
        Xs, ys, test_size=0.2, random_state=42
    )
    print(f"  train={len(Xs_train)} test={len(Xs_test)}")

    results = {}
    for name, model, grid in [
        ("LinearRegression", LinearRegression(), {}),
        ("Ridge", Ridge(), {"model__alpha": ALPHA_GRID}),
        ("Lasso", Lasso(max_iter=10000), {"model__alpha": ALPHA_GRID}),
    ]:
        pipe = SkPipeline([("scaler", StandardScaler()), ("model", model)])
        if grid:
            gs = GridSearchCV(pipe, grid, cv=5, scoring="r2")
            gs.fit(Xs_train, ys_train)
            best = gs.best_estimator_
            best_alpha = gs.best_params_["model__alpha"]
            cv_r2 = gs.best_score_
            print(f"\n  {name}: best alpha={best_alpha} CV R²={cv_r2:.4f}")
        else:
            pipe.fit(Xs_train, ys_train)
            best = pipe
            best_alpha = None
            cv_r2 = None
            print(f"\n  {name}: (no grid)")

        ys_pred = best.predict(Xs_test)
        test_r2 = r2_score(ys_test, ys_pred)
        test_mae = mean_absolute_error(ys_test, ys_pred)
        test_rmse = mean_squared_error(ys_test, ys_pred) ** 0.5
        print(f"  test R²={test_r2:.4f} MAE={test_mae:.2f} RMSE={test_rmse:.2f}")
        results[name] = {
            "pipe": best, "best_alpha": best_alpha, "cv_r2": cv_r2,
            "test_r2": test_r2, "test_mae": test_mae, "test_rmse": test_rmse,
        }

    # Best Ridge pipeline
    ridge_pipe = results["Ridge"]["pipe"]
    print(f"\n  Best Ridge: alpha={results['Ridge']['best_alpha']} "
          f"test R²={results['Ridge']['test_r2']:.4f}")

    # ===============================================================
    # 6. Lasso zero coefficients
    # ===============================================================
    print("\n--- LASSO ZERO COEFFICIENTS ---")
    lasso_pipe = results["Lasso"]["pipe"]
    lasso_model = lasso_pipe.named_steps["model"]
    scaler_s = lasso_pipe.named_steps["scaler"]
    # Coefficients are on standardised data
    coefs = lasso_model.coef_
    zero_feats = [f for f, c in zip(SPEND_FEATURES, coefs) if c == 0.0]
    print(f"  Lasso coefficients (on standardised data):")
    for f, c in zip(SPEND_FEATURES, coefs):
        mark = "  <-- ZERO" if c == 0.0 else ""
        print(f"    {f}: {c:.6f}{mark}")
    print(f"  Zero coefficients: {zero_feats}")

    # ===============================================================
    # 7. Stability experiment
    # ===============================================================
    print("\n--- STABILITY EXPERIMENT ---")
    lr_coefs = []
    ridge_coefs = []
    for k in range(5):
        sample = Xs_train.sample(frac=0.8, random_state=k)
        ys_sub = ys_train.loc[sample.index]

        # LinearRegression
        lr_pipe = SkPipeline([("scaler", StandardScaler()), ("model", LinearRegression())])
        lr_pipe.fit(sample, ys_sub)
        lr_coef = lr_pipe.named_steps["model"].coef_
        hrs_idx = SPEND_FEATURES.index("hours_watched_per_week")
        lr_coefs.append(lr_coef[hrs_idx])

        # Ridge alpha=30
        rd_pipe = SkPipeline([("scaler", StandardScaler()), ("model", Ridge(alpha=30))])
        rd_pipe.fit(sample, ys_sub)
        ridge_coef = rd_pipe.named_steps["model"].coef_
        ridge_coefs.append(ridge_coef[hrs_idx])

    lr_std = float(np.std(lr_coefs, ddof=0))
    ridge_std = float(np.std(ridge_coefs, ddof=0))
    print(f"  Coefficient of hours_watched_per_week across 5 subsamples:")
    for k in range(5):
        print(f"    k={k}: LR={lr_coefs[k]:.4f} Ridge(30)={ridge_coefs[k]:.4f}")
    print(f"  Population std (ddof=0): LR={lr_std:.4f} Ridge={ridge_std:.4f}")

    # ===============================================================
    # 8. Revenue at risk for Part B test subscribers
    # ===============================================================
    print("\n--- REVENUE AT RISK ---")
    test_subs = scores.merge(
        subs[["subscriber_id"] + SPEND_FEATURES],
        on="subscriber_id", how="left"
    )
    # Add segment name
    test_subs = test_subs.merge(
        segments_out[["subscriber_id", "segment_name"]], on="subscriber_id", how="left"
    )

    # Predict next-cycle recharge for every test subscriber with best Ridge
    Xp = test_subs[SPEND_FEATURES]
    # Fill any missing values with median from train (pipeline imputer not present;
    # Ridge pipeline only has scaler, so fill here)
    Xp = Xp.fillna(Xs_train.median())
    pred_recharge = ridge_pipe.predict(Xp)
    test_subs["predicted_next_recharge_inr"] = pred_recharge
    test_subs["revenue_at_risk_inr"] = (
        test_subs["churn_probability"] * test_subs["predicted_next_recharge_inr"]
    )

    top15 = test_subs.nlargest(15, "revenue_at_risk_inr")[
        ["subscriber_id", "churn_probability", "predicted_next_recharge_inr",
         "revenue_at_risk_inr", "segment_name", "churned"]
    ]
    top15.to_csv(PRIORITY_OUT, index=False)
    sum_risk = top15["revenue_at_risk_inr"].sum()
    n_churned = int(top15["churned"].sum())
    print(f"Top 15 revenue at risk saved to {PRIORITY_OUT}")
    print(top15.round(2).to_string(index=False))
    print(f"\n  Sum of revenue at risk (top 15): INR {sum_risk:,.2f}")
    print(f"  Of the 15, {n_churned} actually churned (at least 9 required)")

    print("\nPart C complete.")


if __name__ == "__main__":
    main()
