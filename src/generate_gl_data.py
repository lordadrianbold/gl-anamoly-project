"""
Week 1: synthetic general ledger data generator.

Generates a realistic journal entry dataset with normal transactions plus
six deliberately embedded anomaly patterns, each reflecting a real-world
accounting fraud/error red flag. The true anomaly labels are kept in the
output for evaluation purposes, but every downstream script (Week 3+)
must explicitly exclude `is_anomaly` and `anomaly_type` from model
training — they exist ONLY so we can score an unsupervised model against
ground truth, which is normally impossible in a real unsupervised
setting. Treat these two columns the same way `clean_data.py` treated
leakage columns in the credit-risk project: informative for evaluation,
forbidden as model input.

Anomaly types embedded:
  - round_dollar:     suspiciously round amounts (exactly $10,000.00 etc.)
  - off_hours:        posted on a weekend or late at night
  - unusual_pair:     a debit/credit account combination that rarely occurs
  - threshold_avoid:  amount just under a common approval threshold
  - duplicate:        a near-duplicate of another real entry (double-posting risk)
  - rare_user:        posted by a user who almost never posts
"""

import pandas as pd
import numpy as np
from pathlib import Path
from datetime import datetime, timedelta
from s3_utils import upload_file

# Baked directly into every explicit s3_key call in this project (see
# notes.md and the other two portfolio projects for why: S3_PREFIX only
# applies to uploads WITHOUT an explicit s3_key, which every script here
# uses — so relying on S3_PREFIX alone silently does nothing, exactly the
# bug documented as unresolved in both earlier projects. Fixed properly
# here rather than repeated a third time.)
S3_PROJECT_PREFIX = "gl-anomaly-project/"

np.random.seed(42)

OUT_PATH = Path("data/raw/gl_journal_entries.csv")
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

N_NORMAL = 19600
ANOMALY_COUNTS = {
    "round_dollar": 80,
    "off_hours": 80,
    "unusual_pair": 70,
    "threshold_avoid": 70,
    "duplicate": 60,
    "rare_user": 40,
}

START_DATE = datetime(2025, 1, 1)
END_DATE = datetime(2025, 12, 31)

REGULAR_USERS = ["jsmith", "mjones", "klee", "rpatel", "agarcia", "twong", "dkim", "lchen"]
RARE_USER_POOL = ["former_emp_882", "admin_override", "contractor_temp"]

# Normal debit/credit account pairs, with rough relative frequency weights
NORMAL_PAIRS = [
    ("Cash", "Revenue", 0.22),
    ("Accounts Receivable", "Revenue", 0.14),
    ("Cash", "Accounts Receivable", 0.12),
    ("Cost of Goods Sold", "Inventory", 0.10),
    ("Inventory", "Accounts Payable", 0.10),
    ("Accounts Payable", "Cash", 0.10),
    ("Payroll Expense", "Cash", 0.08),
    ("Rent Expense", "Cash", 0.05),
    ("Utilities Expense", "Cash", 0.04),
    ("Travel Expense", "Cash", 0.03),
    ("Office Supplies Expense", "Cash", 0.02),
]

# Unusual pairs — rarely or never seen in normal operations
UNUSUAL_PAIRS = [
    ("Retained Earnings", "Petty Cash"),
    ("Executive Bonus", "Cash"),
    ("Petty Cash", "Revenue"),
    ("Retained Earnings", "Travel Expense"),
]

ROUND_AMOUNTS = [5000.00, 10000.00, 15000.00, 20000.00, 25000.00, 50000.00]
APPROVAL_THRESHOLD = 10000.00


def random_business_datetime():
    """A random weekday timestamp between 9am and 6pm — normal posting behavior."""
    while True:
        day_offset = np.random.randint(0, (END_DATE - START_DATE).days + 1)
        dt = START_DATE + timedelta(days=int(day_offset))
        if dt.weekday() < 5:  # Mon-Fri only for normal entries
            hour = np.random.randint(9, 18)
            minute = np.random.randint(0, 60)
            return dt.replace(hour=hour, minute=minute)


def random_weekend_or_late_night_datetime():
    """For off_hours anomalies: either a weekend day, or a weekday between 11pm-5am."""
    day_offset = np.random.randint(0, (END_DATE - START_DATE).days + 1)
    dt = START_DATE + timedelta(days=int(day_offset))
    if np.random.rand() < 0.5:
        # force onto a weekend
        while dt.weekday() < 5:
            dt += timedelta(days=1)
        hour = np.random.randint(8, 20)
    else:
        hour = np.random.choice([23, 0, 1, 2, 3, 4])
    minute = np.random.randint(0, 60)
    return dt.replace(hour=hour % 24, minute=minute)


def normal_amount():
    """Lognormal amounts spanning small office purchases to large transactions —
    multiplicative processes like this naturally approximate Benford's Law."""
    return round(float(np.random.lognormal(mean=7.0, sigma=1.3)), 2)


def pick_normal_pair():
    pairs, weights = zip(*[(p[:2], p[2]) for p in NORMAL_PAIRS])
    idx = np.random.choice(len(pairs), p=weights)
    return pairs[idx]


def make_entry(entry_id, dt, user, debit, credit, amount, is_anomaly=0, anomaly_type=""):
    return {
        "entry_id": entry_id,
        "posting_datetime": dt,
        "user_id": user,
        "debit_account": debit,
        "credit_account": credit,
        "amount": amount,
        "description": f"{debit} / {credit} entry",
        "is_anomaly": is_anomaly,
        "anomaly_type": anomaly_type,
    }


def generate_normal_entries(n):
    rows = []
    for i in range(n):
        dt = random_business_datetime()
        user = np.random.choice(REGULAR_USERS)
        debit, credit = pick_normal_pair()
        amount = normal_amount()
        rows.append(make_entry(f"E{i:06d}", dt, user, debit, credit, amount))
    return rows


def generate_round_dollar(n, start_id):
    rows = []
    for i in range(n):
        dt = random_business_datetime()
        user = np.random.choice(REGULAR_USERS)
        debit, credit = pick_normal_pair()
        amount = float(np.random.choice(ROUND_AMOUNTS))
        rows.append(make_entry(f"E{start_id+i:06d}", dt, user, debit, credit, amount,
                                1, "round_dollar"))
    return rows


def generate_off_hours(n, start_id):
    rows = []
    for i in range(n):
        dt = random_weekend_or_late_night_datetime()
        user = np.random.choice(REGULAR_USERS)
        debit, credit = pick_normal_pair()
        amount = normal_amount()
        rows.append(make_entry(f"E{start_id+i:06d}", dt, user, debit, credit, amount,
                                1, "off_hours"))
    return rows


def generate_unusual_pair(n, start_id):
    rows = []
    for i in range(n):
        dt = random_business_datetime()
        user = np.random.choice(REGULAR_USERS)
        debit, credit = UNUSUAL_PAIRS[np.random.randint(len(UNUSUAL_PAIRS))]
        amount = normal_amount()
        rows.append(make_entry(f"E{start_id+i:06d}", dt, user, debit, credit, amount,
                                1, "unusual_pair"))
    return rows


def generate_threshold_avoid(n, start_id):
    rows = []
    for i in range(n):
        dt = random_business_datetime()
        user = np.random.choice(REGULAR_USERS)
        debit, credit = pick_normal_pair()
        amount = round(APPROVAL_THRESHOLD - np.random.uniform(1, 50), 2)
        rows.append(make_entry(f"E{start_id+i:06d}", dt, user, debit, credit, amount,
                                1, "threshold_avoid"))
    return rows


def generate_duplicates(n, start_id, existing_rows):
    """Near-duplicates of real entries — same amount/accounts/user, dated 1-3 days later."""
    rows = []
    source_rows = [existing_rows[i] for i in np.random.choice(len(existing_rows), n, replace=False)]
    for i, src in enumerate(source_rows):
        dt = src["posting_datetime"] + timedelta(days=int(np.random.randint(1, 4)))
        rows.append(make_entry(f"E{start_id+i:06d}", dt, src["user_id"],
                                src["debit_account"], src["credit_account"], src["amount"],
                                1, "duplicate"))
    return rows


def generate_rare_user(n, start_id):
    rows = []
    for i in range(n):
        dt = random_business_datetime()
        user = np.random.choice(RARE_USER_POOL)
        debit, credit = pick_normal_pair()
        amount = normal_amount()
        rows.append(make_entry(f"E{start_id+i:06d}", dt, user, debit, credit, amount,
                                1, "rare_user"))
    return rows


def main():
    all_rows = generate_normal_entries(N_NORMAL)
    next_id = N_NORMAL

    all_rows += generate_round_dollar(ANOMALY_COUNTS["round_dollar"], next_id)
    next_id += ANOMALY_COUNTS["round_dollar"]

    all_rows += generate_off_hours(ANOMALY_COUNTS["off_hours"], next_id)
    next_id += ANOMALY_COUNTS["off_hours"]

    all_rows += generate_unusual_pair(ANOMALY_COUNTS["unusual_pair"], next_id)
    next_id += ANOMALY_COUNTS["unusual_pair"]

    all_rows += generate_threshold_avoid(ANOMALY_COUNTS["threshold_avoid"], next_id)
    next_id += ANOMALY_COUNTS["threshold_avoid"]

    # Duplicates are copied from the NORMAL rows generated so far (not from other anomalies)
    all_rows += generate_duplicates(ANOMALY_COUNTS["duplicate"], next_id, all_rows[:N_NORMAL])
    next_id += ANOMALY_COUNTS["duplicate"]

    all_rows += generate_rare_user(ANOMALY_COUNTS["rare_user"], next_id)
    next_id += ANOMALY_COUNTS["rare_user"]

    df = pd.DataFrame(all_rows)
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)  # shuffle row order
    df = df.sort_values("posting_datetime").reset_index(drop=True)

    df.to_csv(OUT_PATH, index=False)

    total = len(df)
    n_anomalies = df["is_anomaly"].sum()
    print(f"Generated {total:,} journal entries ({n_anomalies} anomalies, "
          f"{n_anomalies/total*100:.2f}% anomaly rate)")
    print(f"\nAnomaly type breakdown:")
    print(df[df["is_anomaly"] == 1]["anomaly_type"].value_counts().to_string())
    print(f"\nSaved to {OUT_PATH}")

    upload_file(OUT_PATH, s3_key=f"{S3_PROJECT_PREFIX}data/raw/gl_journal_entries.csv")


if __name__ == "__main__":
    main()



    