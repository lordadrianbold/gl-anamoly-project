"""
Week 4: autoencoder-based anomaly detection.

An autoencoder learns to compress each entry down to a small "bottleneck"
representation and then reconstruct it back out. Trained on the (mostly
normal) dataset as a whole, it becomes good at reconstructing typical
entries and comparatively bad at reconstructing atypical ones — so
RECONSTRUCTION ERROR itself becomes the anomaly score, with no labels
ever used during training.

This directly tests the hypothesis raised by Week 3's Isolation Forest
result: Isolation Forest struggled specifically on `unusual_pair`
entries (5.7% recall) because that pattern's signal lives in only ONE
of ten features, diluted by nine normal-looking ones, and Isolation
Forest's random per-tree feature splits can miss a single informative
dimension. An autoencoder reconstructs ALL features jointly through a
shared bottleneck every time, so a single badly-reconstructed feature
(a wildly wrong account-pair-frequency prediction) contributes to the
total error regardless of which other features look normal — in
principle a structurally different, and possibly more robust, way of
catching this same anomaly type.
"""

import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from pathlib import Path
from sklearn.preprocessing import StandardScaler
from gl_eval_utils import build_features, evaluate_and_log, recall_by_anomaly_type

DATA_PATH = Path("data/raw/gl_journal_entries.csv")
torch.manual_seed(42)


class Autoencoder(nn.Module):
    """
    Small, deliberately simple architecture for a small (20K rows, 10
    features) tabular dataset — a much bigger network would just
    memorize noise rather than learn a genuine "normal" pattern.
    Bottleneck of 2 forces the model to find real, compressed structure
    rather than trivially copying the input through.
    """
    def __init__(self, input_dim=10):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 8), nn.ReLU(),
            nn.Linear(8, 4), nn.ReLU(),
            nn.Linear(4, 2), nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(2, 4), nn.ReLU(),
            nn.Linear(4, 8), nn.ReLU(),
            nn.Linear(8, input_dim),
        )

    def forward(self, x):
        return self.decoder(self.encoder(x))


def main():
    df = pd.read_csv(DATA_PATH)
    X = build_features(df)
    y_true = df["is_anomaly"]  # held back for evaluation ONLY

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_tensor = torch.tensor(X_scaled, dtype=torch.float32)

    model = Autoencoder(input_dim=X_scaled.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    loss_fn = nn.MSELoss()

    EPOCHS = 100
    BATCH_SIZE = 256
    n_samples = X_tensor.shape[0]

    model.train()
    for epoch in range(EPOCHS):
        # Shuffle each epoch so the model doesn't learn any spurious
        # ordering artifacts from how the data happens to be sorted.
        perm = torch.randperm(n_samples)
        epoch_loss = 0.0
        for i in range(0, n_samples, BATCH_SIZE):
            batch_idx = perm[i:i + BATCH_SIZE]
            batch = X_tensor[batch_idx]

            optimizer.zero_grad()
            reconstructed = model(batch)
            loss = loss_fn(reconstructed, batch)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(batch_idx)

        if (epoch + 1) % 20 == 0:
            print(f"Epoch {epoch + 1}/{EPOCHS}  avg loss={epoch_loss / n_samples:.4f}")

    # Per-row reconstruction error = anomaly score. Computed with
    # gradients disabled (eval mode) since we're just scoring, not training.
    model.eval()
    with torch.no_grad():
        reconstructed = model(X_tensor)
        # Mean squared error per ROW (not averaged across the whole
        # dataset) — this is what turns a single trained model into a
        # per-entry anomaly score.
        reconstruction_error = ((X_tensor - reconstructed) ** 2).mean(dim=1).numpy()

    # Flag the same contamination rate as Isolation Forest (2%) for a
    # fair, apples-to-apples comparison at "the model's own threshold."
    threshold = np.percentile(reconstruction_error, 98)
    predicted_labels = (reconstruction_error >= threshold).astype(int)

    evaluate_and_log("autoencoder", y_true, reconstruction_error, predicted_labels)

    print("\nRecall by anomaly type (which patterns does it actually catch?):")
    breakdown = recall_by_anomaly_type(df, predicted_labels)
    print(breakdown.to_string())

    print("\nDirect comparison to Week 3's Isolation Forest weak spot (unusual_pair):")
    unusual_pair_recall = breakdown.loc["unusual_pair", "recall"] if "unusual_pair" in breakdown.index else 0.0
    print(f"  Autoencoder unusual_pair recall: {unusual_pair_recall:.3f}  (Isolation Forest was 0.057)")


if __name__ == "__main__":
    main()



    