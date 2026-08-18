"""
Week 3: Isolation Forest baseline for anomaly detection.

Isolation Forest works by exploiting a simple idea: anomalous points are
"few and different," so they take fewer random splits to isolate into
their own leaf than a normal point does, buried among thousands of
similar neighbors. No labels are used during training — this is a
genuinely unsupervised model, fit only on the engineered features.

The known contamination rate (2%, since this is synthetic data with
known ground truth) is used here for the model's own threshold — a real
deployment would typically estimate this from audit history, industry
benchmarks, or simply pick based on how many entries an investigation
team can realistically review.
"""

import pandas as pd
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from gl_eval_utils import build_features, evaluate_and_log, recall_by_anomaly_type
from s3_utils import upload_file

S3_PROJECT_PREFIX = "gl-anomaly-project/"

DATA_PATH = Path("data/raw/gl_journal_entries.csv")


def main():
    df = pd.read_csv(DATA_PATH)

    X = build_features(df)
    y_true = df["is_anomaly"]  # held back for evaluation ONLY — never passed to the model

    # Isolation Forest is somewhat scale-sensitive in practice even
    # though it's tree-based (splits are still chosen based on the
    # actual feature value ranges) — scaling keeps amount's huge range
    # from structurally dominating splits over more subtle features.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = IsolationForest(
        n_estimators=200,
        contamination=0.02,  # matches the known synthetic anomaly rate
        random_state=42,
    )
    model.fit(X_scaled)

    # decision_function: higher = more normal, lower = more anomalous.
    # Negating it gives an "anomaly score" where higher = more anomalous,
    # matching the convention evaluate_and_log expects.
    anomaly_scores = -model.decision_function(X_scaled)

    # predict(): -1 for anomalies, 1 for normal, at the contamination
    # threshold set above. Converting to the same 0/1 convention as
    # is_anomaly so precision/recall/F1 compute correctly.
    raw_predictions = model.predict(X_scaled)
    predicted_labels = (raw_predictions == -1).astype(int)

    evaluate_and_log("isolation_forest", y_true, anomaly_scores, predicted_labels)

    print("\nRecall by anomaly type (which patterns does it actually catch?):")
    breakdown = recall_by_anomaly_type(df, predicted_labels)
    print(breakdown.to_string())

    # Save the top flagged entries — this is what an investigator would
    # actually review first in a real deployment.
    df["anomaly_score"] = anomaly_scores
    df["flagged"] = predicted_labels
    top_flagged = df.sort_values("anomaly_score", ascending=False).head(50)
    out_path = Path("results/top_flagged_entries.csv")
    top_flagged.to_csv(out_path, index=False)
    print(f"\nSaved top 50 flagged entries to {out_path}")
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/top_flagged_entries.csv")


if __name__ == "__main__":
    main()




    