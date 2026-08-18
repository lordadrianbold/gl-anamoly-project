"""
Week 2: exploratory analysis of the GL journal entries.

Three analyses:
  1. Benford's Law — leading-digit distribution, comparing normal vs.
     anomalous entries (does the anomaly population actually deviate?)
  2. Timing patterns — posting hour/day-of-week distribution
  3. Account-pair rarity — which debit/credit combinations are common
     vs. rare, which becomes a feature in Week 3

IMPORTANT: this script uses is_anomaly/anomaly_type only to VALIDATE
that the EDA signals actually separate normal from anomalous entries —
exactly the kind of check a real unsupervised project can't normally do,
since real anomaly labels don't exist. Week 3's actual model will NOT
have access to these columns.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from s3_utils import upload_file

S3_PROJECT_PREFIX = "gl-anomaly-project/"

DATA_PATH = Path("data/raw/gl_journal_entries.csv")
PLOTS_DIR = Path("results/eda_plots")
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def leading_digit(amount):
    """
    Extract the first significant (non-zero) digit of a dollar amount,
    which is what Benford's Law makes a prediction about.

    Formats to 2 decimal places first so floating-point noise (e.g.
    999.9999999997) can't shift the digit, then strips leading zeros
    and the decimal point so "0.45" correctly returns 4, not 0.
    Returns None for amounts that are zero or otherwise have no valid
    leading digit, so the caller can safely drop those rows.
    """
    s = f"{amount:.2f}".lstrip("0.")
    return int(s[0]) if s and s[0].isdigit() and s[0] != "0" else None


def benford_analysis(df: pd.DataFrame):
    """
    Compare the leading-digit distribution of normal vs. anomalous
    entries against the theoretical Benford's Law curve.

    Real, organically-generated financial amounts (sums of many
    independent transactions across orders of magnitude) tend to follow
    Benford's Law closely; amounts that are artificially constructed
    (e.g. deliberately kept just under a round approval threshold) don't
    — because forcing a number into a narrow range like $9,951-$9,999
    mechanically forces its leading digit to be 9 far more often than
    chance would predict. This function's whole job is to check whether
    that theoretical difference actually shows up in this dataset.
    """
    df = df.copy()
    # Compute the leading digit for every entry up front, once, rather
    # than recomputing it inside each groupby/filter below.
    df["leading_digit"] = df["amount"].apply(leading_digit)

    # Benford's Law's closed-form prediction: digit d occurs with
    # probability log10(1 + 1/d) — e.g. digit 1 should appear ~30.1% of
    # the time, digit 9 only ~4.6% of the time.
    benford_expected = {d: np.log10(1 + 1 / d) * 100 for d in range(1, 10)}

    # value_counts(normalize=True) gives a proportion (0-1) per digit;
    # multiplying by 100 converts to a percentage so it's directly
    # comparable to benford_expected above. sort_index() puts digits in
    # 1-9 order rather than count order, so the printed table reads
    # naturally top to bottom.
    normal_dist = (
        df[df["is_anomaly"] == 0]["leading_digit"].value_counts(normalize=True).sort_index() * 100
    )
    anomaly_dist = (
        df[df["is_anomaly"] == 1]["leading_digit"].value_counts(normalize=True).sort_index() * 100
    )

    print("=== Benford's Law: normal vs. anomalous entries ===")
    print(f"{'Digit':<8}{'Benford Expected %':<20}{'Normal Entries %':<20}{'Anomalous Entries %':<20}")
    for d in range(1, 10):
        # .get(d, 0) handles the case where a digit never appears in one
        # of the two groups (e.g. if no anomalous entry happens to start
        # with a 3) — without this, a missing key would raise a KeyError
        # instead of just printing 0.00.
        print(f"{d:<8}{benford_expected[d]:<20.2f}{normal_dist.get(d, 0):<20.2f}{anomaly_dist.get(d, 0):<20.2f}")

    fig, ax = plt.subplots(figsize=(9, 5))
    digits = list(range(1, 10))
    # Plot all three curves on the same axes so any divergence between
    # "normal" (should hug the dashed Benford line) and "anomalous"
    # (should visibly deviate) is immediately visible by eye.
    ax.plot(digits, [benford_expected[d] for d in digits], marker="o", label="Benford's Law (expected)", color="black", linestyle="--")
    ax.plot(digits, [normal_dist.get(d, 0) for d in digits], marker="o", label="Normal entries")
    ax.plot(digits, [anomaly_dist.get(d, 0) for d in digits], marker="o", label="Anomalous entries")
    ax.set_xlabel("Leading digit")
    ax.set_ylabel("Frequency (%)")
    ax.set_title("Benford's Law: Normal vs. Anomalous Journal Entries")
    ax.legend()
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "benfords_law.png", dpi=150)
    print(f"\nSaved plot to {PLOTS_DIR / 'benfords_law.png'}")
    upload_file(PLOTS_DIR / "benfords_law.png", s3_key=f"{S3_PROJECT_PREFIX}results/eda_plots/benfords_law.png")


def timing_analysis(df: pd.DataFrame):
    """
    Plot when entries get posted — hour of day and day of week — split
    by normal vs. anomalous. By construction, normal entries only occur
    on weekdays between 9am-6pm, so this is really checking whether the
    off_hours anomaly injections (weekend / late-night postings) show up
    as a visibly distinct pattern, which they should if the generator
    worked as intended.
    """
    df = df.copy()
    # posting_datetime comes in from CSV as plain text, so it must be
    # parsed into a real datetime before .dt accessors (below) will work.
    df["posting_datetime"] = pd.to_datetime(df["posting_datetime"])
    df["hour"] = df["posting_datetime"].dt.hour
    df["day_of_week"] = df["posting_datetime"].dt.day_name()

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left subplot: % of entries posted at each hour of the day (0-23),
    # normal vs. anomalous overlaid as line plots so the shapes are easy
    # to compare directly.
    for label, sub in [("Normal", df[df["is_anomaly"] == 0]), ("Anomalous", df[df["is_anomaly"] == 1])]:
        hour_counts = sub["hour"].value_counts(normalize=True).sort_index() * 100
        axes[0].plot(hour_counts.index, hour_counts.values, marker="o", label=label)
    axes[0].set_xlabel("Hour of day")
    axes[0].set_ylabel("% of entries")
    axes[0].set_title("Posting Time Distribution")
    axes[0].legend()

    # Right subplot: same idea but by day of week. day_order forces
    # Monday-Sunday order rather than whatever order pandas would
    # otherwise sort alphabetically (which would put Friday before
    # Monday) — reindex(day_order) applies that order and .fillna(0)
    # ensures a day with zero entries (e.g. normal entries on Saturday)
    # still shows as a real 0 bar instead of disappearing from the chart.
    day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    for label, sub in [("Normal", df[df["is_anomaly"] == 0]), ("Anomalous", df[df["is_anomaly"] == 1])]:
        day_counts = sub["day_of_week"].value_counts(normalize=True).reindex(day_order).fillna(0) * 100
        axes[1].bar(day_order, day_counts.values, alpha=0.6, label=label)
    axes[1].set_ylabel("% of entries")
    axes[1].set_title("Posting Day-of-Week Distribution")
    axes[1].legend()
    axes[1].tick_params(axis="x", rotation=45)

    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "timing_patterns.png", dpi=150)
    print(f"Saved plot to {PLOTS_DIR / 'timing_patterns.png'}")
    upload_file(PLOTS_DIR / "timing_patterns.png", s3_key=f"{S3_PROJECT_PREFIX}results/eda_plots/timing_patterns.png")


def account_pair_rarity(df: pd.DataFrame):
    """
    Measure how common or rare each debit/credit account combination is,
    and check whether anomalous entries skew toward rarer pairs than
    normal entries do. This becomes an actual engineered feature in
    Week 3 (a "how unusual is this account pair" score the model can
    use) — this function both computes and validates it.
    """
    df = df.copy()
    # Combine debit+credit into one string key (e.g. "Cash / Revenue")
    # so frequency can be counted per PAIR, not per individual account.
    df["account_pair"] = df["debit_account"] + " / " + df["credit_account"]

    pair_counts = df["account_pair"].value_counts()
    # Raw counts (pair_counts) are useful for the printed table and bar
    # chart below; the normalized version (pair_freq, a 0-1 proportion)
    # is what actually gets used as a per-row feature/lookup later,
    # since a proportion is comparable across datasets of different size
    # in a way a raw count isn't.
    pair_freq = pair_counts / len(df)

    print("\n=== Account pair frequency ===")
    print(pair_counts.to_string())

    # Map each row to its own pair's frequency, then compare the AVERAGE
    # frequency of the pairs normal entries use vs. the pairs anomalous
    # entries use. If unusual_pair anomalies are working as intended,
    # the anomalous average should be meaningfully lower (rarer pairs).
    df["pair_frequency"] = df["account_pair"].map(pair_freq)
    normal_avg_freq = df[df["is_anomaly"] == 0]["pair_frequency"].mean()
    anomaly_avg_freq = df[df["is_anomaly"] == 1]["pair_frequency"].mean()
    print(f"\nAverage account-pair frequency, normal entries: {normal_avg_freq:.4f}")
    print(f"Average account-pair frequency, anomalous entries: {anomaly_avg_freq:.4f}")
    print("(Lower = rarer pairs — anomalous entries should skew lower if unusual_pair is a real signal)")

    # Horizontal bar chart, sorted ascending so the rarest (most
    # interesting) pairs land at the top of the plot, closest to the
    # title, rather than being buried at the bottom under common pairs.
    fig, ax = plt.subplots(figsize=(10, 6))
    pair_counts.sort_values().plot(kind="barh", ax=ax)
    ax.set_xlabel("Count")
    ax.set_title("Account Pair Frequency (all entries)")
    plt.tight_layout()
    plt.savefig(PLOTS_DIR / "account_pair_frequency.png", dpi=150)
    print(f"Saved plot to {PLOTS_DIR / 'account_pair_frequency.png'}")
    upload_file(PLOTS_DIR / "account_pair_frequency.png", s3_key=f"{S3_PROJECT_PREFIX}results/eda_plots/account_pair_frequency.png")

    # Save the frequency LOOKUP TABLE (not the whole dataframe) to disk —
    # this is the reusable artifact Week 3's feature engineering will
    # load and map onto new rows, so it only needs to be computed once
    # here rather than recomputed inside every model script.
    pair_freq.to_csv(Path("data/processed/account_pair_frequency.csv"))
    print(f"Saved account pair frequency table to data/processed/account_pair_frequency.csv")
    upload_file(Path("data/processed/account_pair_frequency.csv"), s3_key=f"{S3_PROJECT_PREFIX}data/processed/account_pair_frequency.csv")


def main():
    df = pd.read_csv(DATA_PATH)
    benford_analysis(df)
    print()
    timing_analysis(df)
    print()
    account_pair_rarity(df)


if __name__ == "__main__":
    main()




    