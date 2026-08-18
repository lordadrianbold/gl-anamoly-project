"""
Shared feature engineering and evaluation utilities for Weeks 3-4.

Centralizes feature building so both the Isolation Forest baseline
(Week 3) and the autoencoder (Week 4) evaluate on the EXACT SAME
engineered features — a fair, direct comparison, same pattern as
eval_utils.py in the credit-risk project.

CRITICAL DISCIPLINE: is_anomaly and anomaly_type must never appear in
the feature matrix X. They exist ONLY so log_result() below can score a
model's flagged entries against ground truth AFTER the model has already
made its (label-blind) decision — exactly like a real fraud investigation
team would validate a detection system against known historical cases,
without the system itself ever having seen those cases labeled.
"""

import pandas as pd
import numpy as np
from pathlib import Path
from sklearn.metrics import roc_auc_score, average_precision_score, precision_score, recall_score, f1_score
from s3_utils import upload_file

RESULTS_PATH = Path("results/anomaly_model_comparison.csv")
RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)

PAIR_FREQ_PATH = Path("data/processed/account_pair_frequency.csv")

S3_PROJECT_PREFIX = "gl-anomaly-project/"


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Turn raw journal entry columns into a numeric feature matrix, using
    ONLY information that would genuinely be available at the time an
    entry is posted — no ground-truth anomaly information anywhere here.

    Each feature is deliberately designed to capture one of the known
    anomaly patterns from the data generator, WITHOUT referencing the
    labels directly — the model has to actually learn to separate normal
    from anomalous using these signals on its own; nothing here tells it
    "this row is anomalous."
    """
    df = df.copy()
    df["posting_datetime"] = pd.to_datetime(df["posting_datetime"])

    features = pd.DataFrame(index=df.index)

    # Raw and log-scaled amount — log scale matters here because a
    # few very large legitimate transactions would otherwise dominate
    # the isolation forest's splits purely on magnitude, drowning out
    # the more subtle timing/pattern signals.
    features["amount"] = df["amount"]
    features["log_amount"] = np.log1p(df["amount"])

    # Timing features — directly targets the off_hours anomaly pattern.
    features["hour"] = df["posting_datetime"].dt.hour
    features["is_weekend"] = (df["posting_datetime"].dt.dayofweek >= 5).astype(int)
    features["is_late_night"] = df["posting_datetime"].dt.hour.isin([23, 0, 1, 2, 3, 4]).astype(int)

    # Distance to the nearest round thousand — targets round_dollar
    # (distance = 0) and, less directly, threshold_avoid (distance is
    # small but nonzero, since $9,975 is close to $10,000 without being
    # exactly round).
    features["dist_to_round_thousand"] = df["amount"].apply(
        lambda a: min(a % 1000, 1000 - (a % 1000))
    )

    # Distance below the known $10,000 approval threshold — targets
    # threshold_avoid specifically. Only meaningful for amounts actually
    # below the threshold; amounts above it get a large placeholder
    # distance so they don't look artificially "close" to the threshold
    # from the wrong side.
    features["dist_below_threshold"] = df["amount"].apply(
        lambda a: (10000 - a) if a < 10000 else 10000
    )

    # Account-pair rarity — targets unusual_pair. Reuses the frequency
    # table computed in Week 2's EDA rather than recomputing it here, so
    # there's one single source of truth for "how common is this pair."
    # A pair never seen in that table (shouldn't happen here, but
    # defensively handled) gets a conservative "moderately common"
    # default of 0.01 rather than crashing or silently becoming NaN.
    pair_freq = pd.read_csv(PAIR_FREQ_PATH, index_col=0).iloc[:, 0]
    account_pair = df["debit_account"] + " / " + df["credit_account"]
    features["account_pair_frequency"] = account_pair.map(pair_freq).fillna(0.01)

    # User posting frequency — targets rare_user. Computed fresh here
    # (not from a saved table) since, unlike account pairs, this is
    # cheap to compute directly and doesn't need to be shared/reused
    # elsewhere yet.
    user_freq = df["user_id"].value_counts(normalize=True)
    features["user_frequency"] = df["user_id"].map(user_freq)

    # Exact-duplicate signal — targets duplicate. Counts how many OTHER
    # rows share the exact same amount, accounts, and user as this one;
    # a genuine duplicate posting will have at least one match, while a
    # normal, one-off transaction won't. Subtracting 1 excludes the row
    # matching itself.
    dup_key = df["user_id"] + "|" + df["debit_account"] + "|" + df["credit_account"] + "|" + df["amount"].astype(str)
    dup_counts = dup_key.value_counts()
    features["duplicate_count"] = dup_key.map(dup_counts) - 1

    return features


def evaluate_and_log(model_name: str, y_true, anomaly_scores, predicted_labels):
    """
    Score a model's output against the held-back ground truth labels.

    anomaly_scores: continuous score where HIGHER = more anomalous
                    (used for ROC-AUC, PR-AUC, and top-K precision —
                    ranking-based metrics that don't depend on picking
                    an exact threshold)
    predicted_labels: the model's own binary anomaly/normal decision
                       (used for precision/recall/F1 at whatever
                       threshold the model itself chose, e.g. via its
                       contamination parameter)
    """
    roc_auc = roc_auc_score(y_true, anomaly_scores)
    pr_auc = average_precision_score(y_true, anomaly_scores)
    precision = precision_score(y_true, predicted_labels, zero_division=0)
    recall = recall_score(y_true, predicted_labels, zero_division=0)
    f1 = f1_score(y_true, predicted_labels, zero_division=0)

    # Top-K precision: if you investigated exactly as many entries as
    # are truly anomalous (K = true anomaly count), what fraction would
    # actually be real anomalies? This is a natural, threshold-free way
    # to communicate performance to a non-technical audit team: "if you
    # review the top 400 flagged entries, X% are real."
    k = int(y_true.sum())
    top_k_idx = np.argsort(anomaly_scores)[::-1][:k]
    top_k_precision = y_true.iloc[top_k_idx].sum() / k if hasattr(y_true, "iloc") else y_true[top_k_idx].sum() / k

    print(f"\n{model_name}:")
    print(f"  ROC-AUC: {roc_auc:.3f}  PR-AUC: {pr_auc:.3f}")
    print(f"  At model's own threshold — Precision: {precision:.3f}  Recall: {recall:.3f}  F1: {f1:.3f}")
    print(f"  Top-{k} precision (investigate exactly as many as are truly anomalous): {top_k_precision:.3f}")

    row = pd.DataFrame([{
        "model": model_name, "roc_auc": roc_auc, "pr_auc": pr_auc,
        "precision": precision, "recall": recall, "f1": f1,
        "top_k_precision": top_k_precision,
    }])

    if RESULTS_PATH.exists():
        existing = pd.read_csv(RESULTS_PATH)
        existing = existing[existing["model"] != model_name]
        combined = pd.concat([existing, row], ignore_index=True)
    else:
        combined = row

    combined.to_csv(RESULTS_PATH, index=False)
    upload_file(RESULTS_PATH, s3_key=f"{S3_PROJECT_PREFIX}results/anomaly_model_comparison.csv")


def recall_by_anomaly_type(df: pd.DataFrame, predicted_labels) -> pd.DataFrame:
    """
    Break down recall by WHICH anomaly pattern was caught vs. missed —
    the single most useful diagnostic for this project, since "62%
    overall recall" hides whether the model is catching round-dollar
    fraud but missing duplicates entirely, which matters enormously to
    someone deciding whether to trust this system for a specific type
    of investigation.
    """
    df = df.copy()
    df["predicted"] = predicted_labels
    anomalies = df[df["is_anomaly"] == 1]
    breakdown = anomalies.groupby("anomaly_type")["predicted"].agg(
        total="count", caught="sum"
    )
    breakdown["recall"] = breakdown["caught"] / breakdown["total"]
    return breakdown.sort_values("recall")




