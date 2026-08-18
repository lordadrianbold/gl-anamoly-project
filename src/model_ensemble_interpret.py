"""
Week 5: ensemble combination + interpretation + investigation prioritization.

Three things, built directly on Week 3/4's finding that Isolation Forest
and the autoencoder have genuinely complementary (not overlapping)
strengths:

1. Ensemble scoring — does combining both models catch more than either
   alone, especially on unusual_pair (the shared weak point)?
2. Per-entry explanation — for each flagged entry, which specific
   feature(s) actually drove the flag? Uses simple z-score deviation
   rather than SHAP, since SHAP doesn't have clean, fast support for
   autoencoder reconstruction-error models the way it does for trees —
   z-scores work identically for both model types and are exactly how a
   human investigator already thinks about "how unusual is this value."
3. Investigation prioritization — a ranked worklist with a deliberately
   chosen cutoff based on a stated cost assumption, mirroring the
   threshold-selection framing from the credit-risk project.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from pathlib import Path
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from gl_eval_utils import build_features, evaluate_and_log, recall_by_anomaly_type
from s3_utils import upload_file

S3_PROJECT_PREFIX = "gl-anomaly-project/"

DATA_PATH = Path("data/raw/gl_journal_entries.csv")
RESULTS_DIR = Path("results")
# Fixed seed so torch's random weight initialization and shuffling are
# reproducible run to run — without this, the autoencoder trained here
# could learn a slightly different function each time the script runs.
torch.manual_seed(42)


class Autoencoder(nn.Module):
    """
    Same small architecture as Week 4 (10 -> 8 -> 4 -> 2 -> 4 -> 8 -> 10),
    retrained here from scratch rather than loaded from a saved file —
    keeps this script fully self-contained, at the cost of a short
    retraining wait each time it runs.
    """
    def __init__(self, input_dim=10):
        super().__init__()
        # Encoder: compresses the input down to a 2-dimensional
        # "bottleneck" — forcing the network through such a narrow
        # middle layer is what makes it actually learn compressed
        # structure, rather than trivially copying the input straight
        # through to the output.
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8), nn.ReLU(),
            nn.Linear(8, 4), nn.ReLU(),
            nn.Linear(4, 2), nn.ReLU(),
        )
        # Decoder: the mirror image of the encoder, expanding the
        # 2-dimensional bottleneck back out to the original 10 features.
        self.decoder = nn.Sequential(
            nn.Linear(2, 4), nn.ReLU(),
            nn.Linear(4, 8), nn.ReLU(),
            nn.Linear(8, input_dim),
        )

    def forward(self, x):
        # Full round-trip: compress, then reconstruct. The GAP between
        # this reconstruction and the real input (computed later, not
        # here) is what becomes the anomaly score.
        return self.decoder(self.encoder(x))


def normalize_0_1(scores: np.ndarray) -> np.ndarray:
    """
    Min-max normalize a score array into the [0, 1] range.

    Isolation Forest's decision_function and the autoencoder's MSE
    reconstruction error live on completely different numeric scales
    (one might range from -0.1 to 0.2, the other from 0 to 50) — without
    normalizing both onto the same [0, 1] scale first, averaging them
    together later would just be dominated by whichever score happens to
    have larger raw numbers, not whichever one is actually more
    confident.
    """
    return (scores - scores.min()) / (scores.max() - scores.min())


def fit_isolation_forest(X_scaled):
    """
    Train Isolation Forest and return both a continuous anomaly score
    and the model's own binary flag, matching the pattern from Week 3.
    """
    model = IsolationForest(n_estimators=200, contamination=0.02, random_state=42)
    model.fit(X_scaled)
    # decision_function: HIGHER = more normal. Negating it flips the
    # convention to HIGHER = more anomalous, matching what
    # evaluate_and_log() and the ensemble logic below both expect.
    scores = -model.decision_function(X_scaled)
    # predict() returns -1 for anomalies and 1 for normal points, at the
    # threshold implied by contamination=0.02 above. Converting to 1/0
    # matches the same convention used by the is_anomaly ground-truth column.
    predicted = (model.predict(X_scaled) == -1).astype(int)
    return scores, predicted


def fit_autoencoder(X_scaled):
    """
    Train the autoencoder and return a continuous anomaly score
    (reconstruction error) plus a binary flag at the same 2% contamination
    rate as Isolation Forest, for a fair, apples-to-apples comparison.
    """
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
    model = Autoencoder(input_dim=X_scaled.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    n_samples = X_tensor.shape[0]
    model.train()
    for epoch in range(100):
        # Reshuffle row order every epoch so the model doesn't
        # accidentally learn anything from how rows happen to be sorted
        # in the CSV (e.g. by posting_datetime).
        perm = torch.randperm(n_samples)
        for i in range(0, n_samples, 256):
            batch = X_tensor[perm[i:i + 256]]
            optimizer.zero_grad()
            # The training objective IS the reconstruction: how close
            # can the model get its own output back to its own input?
            loss = loss_fn(model(batch), batch)
            loss.backward()
            optimizer.step()

    # eval() + no_grad(): switches off training-only behavior and
    # disables gradient tracking, since we're only scoring now, not
    # learning anything further — this also makes scoring noticeably faster.
    model.eval()
    with torch.no_grad():
        reconstructed = model(X_tensor)
        # Mean squared error PER ROW (dim=1 collapses across the 10
        # features for each row individually) — this row-level average
        # is what turns one trained model into one anomaly score per entry.
        scores = ((X_tensor - reconstructed) ** 2).mean(dim=1).numpy()
    # Flag the highest-error 2% of entries, matching Isolation Forest's
    # contamination rate for a fair side-by-side comparison.
    threshold = np.percentile(scores, 98)
    predicted = (scores >= threshold).astype(int)
    return scores, predicted


def explain_top_entries(df, X, ensemble_score, top_n=20):
    """
    For the top N highest-scored entries, report the 3 features with the
    largest absolute z-score (standardized deviation from the population
    mean) — a simple, transparent, model-agnostic way to answer "why was
    this flagged" that works identically whether the flag came from
    Isolation Forest or the autoencoder.
    """
    # Standardize every feature to mean=0, std=1 so z-scores across
    # DIFFERENT features (e.g. amount vs. hour) are directly comparable —
    # without this, a feature with naturally large raw numbers would look
    # "more extreme" than one with small raw numbers even if neither is
    # actually more unusual.
    z_scores = (X - X.mean()) / X.std()

    df = df.copy()
    df["ensemble_score"] = ensemble_score
    # Take only the N highest-scored rows — these are the entries an
    # investigator would actually look at first, so there's no need to
    # explain all 20,000 rows.
    top_entries = df.sort_values("ensemble_score", ascending=False).head(top_n)

    explanations = []
    for idx in top_entries.index:
        # For this one row, find which 3 features have the largest
        # ABSOLUTE z-score — .abs() so a feature that's unusually LOW
        # (e.g. a very negative z-score) is treated as just as
        # noteworthy as one that's unusually HIGH.
        row_z = z_scores.loc[idx].abs().sort_values(ascending=False)
        top_features = row_z.head(3)
        # Build a human-readable string like "hour (z=+3.8); amount (z=+5.2)"
        # — the +.1f format always shows a sign, making it immediately
        # clear whether the feature was unusually high or low.
        reasons = "; ".join(
            f"{feat} (z={z_scores.loc[idx, feat]:+.1f})" for feat in top_features.index
        )
        explanations.append(reasons)

    top_entries = top_entries.copy()
    top_entries["top_reasons"] = explanations
    # Keep only the columns an investigator actually needs to see —
    # is_anomaly/anomaly_type ARE included here (unlike in build_features),
    # since this output is for a human reviewer, not for the model itself.
    out_cols = ["entry_id", "posting_datetime", "user_id", "debit_account",
                "credit_account", "amount", "ensemble_score", "top_reasons",
                "is_anomaly", "anomaly_type"]
    out_path = RESULTS_DIR / "flagged_entries_explained.csv"
    top_entries[out_cols].to_csv(out_path, index=False)
    print(f"\nSaved top {top_n} flagged entries with explanations to {out_path}")
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/flagged_entries_explained.csv")
    return top_entries[out_cols]


def investigation_prioritization(df, ensemble_score, miss_cost_ratio=20):
    """
    Simulate different investigation worklist sizes (top-K by ensemble
    score) and find the size that minimizes total cost, given a stated
    assumption: missing a true anomaly costs `miss_cost_ratio` times
    what investigating one entry costs. This mirrors the FN-cost-ratio
    threshold framing from the credit-risk project — the "right" worklist
    size is a business decision informed by relative costs, not a fixed
    rule.
    """
    y_true = df["is_anomaly"].values
    # argsort gives ascending order by default; [::-1] reverses it so the
    # HIGHEST-scored (most anomalous-looking) entries come first — this
    # ordering is what "top-K" actually means below.
    order = np.argsort(ensemble_score)[::-1]
    sorted_labels = y_true[order]

    total_anomalies = y_true.sum()
    # A representative spread of possible worklist sizes to compare —
    # deliberately includes sizes both smaller and larger than the true
    # anomaly count (400), since the optimal size isn't assumed in advance.
    k_options = [50, 100, 200, 300, 400, 500, 600, 800, 1000]
    results = []
    for k in k_options:
        # Since sorted_labels is already ordered highest-score-first,
        # the first k entries ARE exactly "the top k by score" — summing
        # their true labels gives how many real anomalies are among them.
        caught = sorted_labels[:k].sum()
        missed = total_anomalies - caught
        investigation_cost = k * 1  # 1 cost unit per entry an analyst reviews
        missed_cost = missed * miss_cost_ratio  # each missed anomaly costs more
        total_cost = investigation_cost + missed_cost
        results.append({
            "worklist_size": k, "caught": int(caught), "missed": int(missed),
            "precision": caught / k, "recall": caught / total_anomalies,
            "total_cost": total_cost,
        })

    results_df = pd.DataFrame(results)
    print(f"\n=== Investigation worklist sizing (assuming a missed anomaly costs "
          f"{miss_cost_ratio}x an investigated entry) ===")
    print(results_df.to_string(index=False))

    # idxmin() finds the ROW with the lowest total_cost — .loc[] then
    # pulls that entire row out as the recommended worklist size.
    best = results_df.loc[results_df["total_cost"].idxmin()]
    print(f"\nRecommended worklist size: {int(best['worklist_size'])} entries "
          f"(catches {best['recall']*100:.1f}% of true anomalies at "
          f"{best['precision']*100:.1f}% precision, lowest total cost)")

    out_path = RESULTS_DIR / "worklist_sizing.csv"
    results_df.to_csv(out_path, index=False)
    print(f"Saved worklist sizing table to {out_path}")
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/worklist_sizing.csv")

    plot_worklist_sizing(results_df, best)


def plot_worklist_sizing(results_df: pd.DataFrame, best_row: pd.Series):
    """
    Visualize the cost-tradeoff behind the worklist size recommendation:
    total cost (left axis) dips to a minimum at the recommended size,
    while precision (right axis) predictably declines as the worklist
    grows and pulls in progressively less-confident flagged entries.
    Two axes on one chart makes the actual tradeoff visible at a glance,
    rather than requiring a reader to cross-reference two separate plots.
    """
    fig, ax1 = plt.subplots(figsize=(10, 6))

    color_cost = "tab:red"
    ax1.set_xlabel("Worklist size (entries investigated)")
    ax1.set_ylabel("Total cost (investigation + missed-anomaly cost)", color=color_cost)
    ax1.plot(results_df["worklist_size"], results_df["total_cost"], marker="o", color=color_cost, label="Total cost")
    ax1.tick_params(axis="y", labelcolor=color_cost)

    # Mark the recommended (lowest-cost) point directly on the chart,
    # rather than leaving the reader to find it in a separate table.
    ax1.scatter([best_row["worklist_size"]], [best_row["total_cost"]],
                color="black", s=120, zorder=5, marker="*",
                label=f"Recommended: {int(best_row['worklist_size'])} entries")
    ax1.legend(loc="upper center")

    # Second y-axis (twinx) sharing the same x-axis, so precision can be
    # plotted alongside cost without needing a wildly different scale
    # (cost is in the thousands, precision is 0-1) to distort one chart.
    ax2 = ax1.twinx()
    color_precision = "tab:blue"
    ax2.set_ylabel("Precision (of flagged entries, % genuinely anomalous)", color=color_precision)
    ax2.plot(results_df["worklist_size"], results_df["precision"], marker="s",
             color=color_precision, linestyle="--", label="Precision")
    ax2.tick_params(axis="y", labelcolor=color_precision)

    plt.title("Investigation Worklist Sizing: Cost vs. Precision Tradeoff")
    fig.tight_layout()
    out_path = RESULTS_DIR / "eda_plots" / "worklist_cost_tradeoff.png"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=150)
    print(f"Saved worklist cost-tradeoff chart to {out_path}")
    upload_file(out_path, s3_key=f"{S3_PROJECT_PREFIX}results/eda_plots/worklist_cost_tradeoff.png")


def main():
    df = pd.read_csv(DATA_PATH)
    X = build_features(df)
    # Held back for evaluation ONLY — neither model below ever sees this.
    y_true = df["is_anomaly"]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    print("Fitting Isolation Forest...")
    if_scores, if_predicted = fit_isolation_forest(X_scaled)

    print("Training autoencoder...")
    ae_scores, ae_predicted = fit_autoencoder(X_scaled)

    # --- Ensemble 1: averaged normalized scores ---
    # Put both models' scores on the same [0, 1] scale, then simply
    # average them into one combined score per entry.
    if_norm = normalize_0_1(if_scores)
    ae_norm = normalize_0_1(ae_scores)
    ensemble_avg_score = (if_norm + ae_norm) / 2
    # Same 2%-contamination convention as the individual models, applied
    # to the combined score this time.
    ensemble_avg_threshold = np.percentile(ensemble_avg_score, 98)
    ensemble_avg_predicted = (ensemble_avg_score >= ensemble_avg_threshold).astype(int)

    evaluate_and_log("ensemble_average", y_true, ensemble_avg_score, ensemble_avg_predicted)
    print("\nRecall by anomaly type (ensemble average):")
    print(recall_by_anomaly_type(df, ensemble_avg_predicted).to_string())

    # --- Ensemble 2: logical OR (flagged by EITHER model individually) ---
    # Bitwise OR: an entry is flagged if Isolation Forest flagged it,
    # the autoencoder flagged it, or both — this can only ever match or
    # exceed either individual model's recall, by definition, since it's
    # strictly adding more flagged entries, never removing any.
    ensemble_or_predicted = ((if_predicted == 1) | (ae_predicted == 1)).astype(int)
    # For a continuous score to RANK the OR ensemble's entries too (not
    # just a yes/no flag), take whichever model considered this specific
    # entry MORE anomalous — its "best case" score.
    ensemble_or_score = np.maximum(if_norm, ae_norm)

    evaluate_and_log("ensemble_or", y_true, ensemble_or_score, ensemble_or_predicted)
    print("\nRecall by anomaly type (ensemble OR — flagged by either model):")
    or_breakdown = recall_by_anomaly_type(df, ensemble_or_predicted)
    print(or_breakdown.to_string())

    # Direct, explicit check of the specific hypothesis raised at the end
    # of Week 4 — does combining the two models finally catch more
    # unusual_pair entries than either did alone?
    print("\n=== Did the OR ensemble actually close the unusual_pair gap? ===")
    if "unusual_pair" in or_breakdown.index:
        print(f"  Isolation Forest alone: 5.7%  |  Autoencoder alone: 1.4%  |  "
              f"OR ensemble: {or_breakdown.loc['unusual_pair', 'recall']*100:.1f}%")

    # --- Interpretation + prioritization, using the OR ensemble (best recall) ---
    # The OR ensemble is used here specifically because it has the
    # highest overall recall of the three options tested — the most
    # complete candidate worklist for an investigator to actually review.
    explain_top_entries(df, X, ensemble_or_score, top_n=20)
    investigation_prioritization(df, ensemble_or_score, miss_cost_ratio=20)


if __name__ == "__main__":
    main()



    