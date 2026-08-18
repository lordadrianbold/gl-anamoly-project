# Project Notes: General Ledger Anomaly Detection

*(to be filled in week by week, following the same pattern as the
credit-risk and time-series forecasting projects)*

## Week 1: Synthetic GL data generation

- **Dataset**: 20,000 journal entries generated (`generate_gl_data.py`),
  400 deliberately embedded anomalies (2.00% rate) across six distinct
  patterns: `round_dollar` (80), `off_hours` (80), `unusual_pair` (70),
  `threshold_avoid` (70), `duplicate` (60), `rare_user` (40).
- **Verified, not just assumed realistic**: ran a real Benford's Law
  check on the normal-entry population before trusting the generator —
  observed leading-digit distribution matched theoretical Benford's Law
  almost exactly (e.g. digit 1: 30.10% observed vs. 30.10% expected).
  This matters for two reasons: it confirms the synthetic "normal"
  population looks like real financial data statistically (not just
  superficially plausible), and it sets up Week 2's EDA — which will
  specifically look for Benford's Law *violations* as one anomaly
  signal — on a baseline that's actually sound to compare against.
- **Every anomaly type spot-checked individually**, not just trusted by
  construction: confirmed off-hours entries are genuinely on weekends or
  late night (55/80 weekend, 39/80 late-night, some overlapping),
  confirmed normal entries are 100% weekday/business-hours, confirmed
  round-dollar amounts are exact even-thousands, confirmed
  threshold-avoidance amounts land just under $10,000
  ($9,951–$9,999), confirmed the three rare-user identities never
  appear in the normal population, and confirmed a sampled "duplicate"
  entry has a real matching original (same amount/account/user, posted
  2 days apart).
- **Ground-truth labels (`is_anomaly`, `anomaly_type`) are kept in the
  dataset but must be treated exactly like the leakage columns in the
  credit-risk project** — informative for evaluating the unsupervised
  models later, forbidden as model input. This is what makes rigorous
  quantitative evaluation of an unsupervised method possible here, which
  isn't normally available in a real unsupervised setting with no
  ground truth at all.

## Week 2: Exploratory analysis

- **Benford's Law — a real, causally-explained finding, not just a
  pattern that happened to appear**: normal entries track theoretical
  Benford's Law almost exactly (digit 1: 30.10% vs. 30.10% expected).
  Anomalous entries show a dramatic spike at leading digit 9 (21.75%
  observed vs. 4.58% expected) — traced directly to the cause: **all 70
  `threshold_avoid` entries** (amounts deliberately generated in the
  $9,951–$9,999 range to stay just under the $10,000 approval threshold)
  necessarily start with digit 9. This is a genuine, real-world-relevant
  insight worth stating plainly: **threshold-avoidance fraud is directly
  detectable via Benford's Law**, since deliberately staying just under a
  round approval limit forces leading digits to cluster unnaturally.
- **Timing patterns cleanly separate the populations**: normal entries
  are, by construction, exclusively weekday/9am-6pm; anomalous entries
  spread across all 24 hours and meaningfully populate Saturday/Sunday
  (12.5% and 5.8% of the anomaly population respectively, vs. 0% for
  normal entries). A clean, expected signal — confirms the `off_hours`
  injection worked as intended.
- **Account-pair rarity confirms a strong, usable signal**: the four
  unusual pairs (e.g. `Retained Earnings / Petty Cash`,
  `Executive Bonus / Cash`) each occur only 17-18 times across the entire
  20,000-entry dataset, versus thousands of occurrences for normal pairs
  like `Cash / Revenue` (4,360). Average pair-frequency is meaningfully
  lower for anomalous entries (0.1014) than normal ones (0.1235) —
  a real, exploitable feature for Week 3's model, not just a
  by-construction artifact, since an isolation forest or autoencoder has
  to actually learn this frequency structure from the data, not read it
  off a label.
- All three EDA visuals (Benford's Law comparison, timing distribution,
  account-pair frequency) are saved to `results/eda_plots/` and a
  reusable account-pair frequency table saved to
  `data/processed/account_pair_frequency.csv` for Week 3 feature
  engineering.

## Week 3: Isolation Forest baseline

- **Shared feature engineering module built** (`gl_eval_utils.py`), with
  strict leakage discipline mirroring the credit-risk project:
  `is_anomaly`/`anomaly_type` are used only inside `evaluate_and_log()`
  and `recall_by_anomaly_type()`, never inside `build_features()`. Ten
  engineered features, each deliberately targeting one known anomaly
  pattern: `amount`/`log_amount`, `hour`, `is_weekend`, `is_late_night`,
  `dist_to_round_thousand`, `dist_below_threshold`,
  `account_pair_frequency` (reusing Week 2's saved lookup table),
  `user_frequency`, and `duplicate_count`.
- **Verified before trusting it**: spot-checked a known `round_dollar`
  entry against a normal entry — confirmed `dist_to_round_thousand`
  correctly reads 0.0 for the anomaly vs. a real nonzero distance
  (450.19) for the normal entry, and confirmed zero NaN values across
  all 20,000 rows before running any model.

- **Overall result**: ROC-AUC 0.933, PR-AUC 0.245. At the model's own
  2%-contamination threshold: precision 0.325, recall 0.325 — meaning
  roughly a third of everything flagged is genuinely anomalous, and
  roughly a third of true anomalies get caught. Framed for a
  non-technical audience: **if an investigator reviewed exactly the top
  400 flagged entries (matching the true anomaly count), 32.5% would be
  real anomalies** — a real, usable starting point, not a finished
  detection system.

- **Recall varies enormously by anomaly type — the single most
  important finding of this week**:

  | Anomaly type | Recall |
  |---|---|
  | threshold_avoid | 58.6% |
  | duplicate | 46.7% |
  | round_dollar | 45.0% |
  | off_hours | 20.0% |
  | rare_user | 12.5% |
  | unusual_pair | 5.7% |

- **Investigated the worst case (`unusual_pair`, 5.7% recall) directly
  rather than just reporting the number** — this pattern is rare by
  construction (17-18 occurrences out of 20,000) and should be trivially
  easy to isolate on `account_pair_frequency` alone, so the low recall
  was worth understanding, not just noting. Two compounding causes,
  confirmed by direct inspection:
  1. The signal is real but only moderate in z-score terms (~-2.1 std
     devs), because normal account pairs themselves vary hugely in
     frequency (399 to 4,360 occurrences) — this inflates the "normal"
     spread and dilutes how extreme the rare pairs actually look
     statistically.
  2. Every OTHER feature for `unusual_pair` entries looks completely
     normal (typical amounts, typical timing, typical users) — so 9 of
     10 features carry zero signal for this specific anomaly type.
     Isolation Forest chooses split features at random when building
     each tree, so when only 1 of 10 dimensions is informative, there's
     a real chance a given tree isolates on the wrong 9 dimensions
     before ever touching the one that matters.
  This is a genuine, diagnosed limitation of Isolation Forest — not "the
  model is bad," but specifically "Isolation Forest struggles when an
  anomaly signal is concentrated in one feature and diluted among many
  uninformative ones." This sets up a direct, testable question for
  Week 4: does an autoencoder (which weighs all features via learned
  reconstruction, not random per-tree splits) handle this case
  differently?
- Top 50 highest-scored entries saved to
  `results/top_flagged_entries.csv` — what an investigator would
  actually review first in a real deployment.

## Week 4: Autoencoder

- **Architecture**: deliberately small (10 → 8 → 4 → 2 → 4 → 8 → 10),
  trained 100 epochs with batched Adam/MSE on the full dataset,
  unsupervised — reconstruction error becomes the per-entry anomaly
  score, same 2% contamination threshold as Isolation Forest for a fair
  comparison.

- **Overall result: dramatically stronger than Isolation Forest**.
  ROC-AUC 0.971 (vs. 0.933), PR-AUC 0.632 (vs. 0.245), and at the
  model's own threshold: precision/recall/F1 all 0.568 (vs. 0.325) —
  nearly double the useful signal.

- **The Week 3 hypothesis was tested directly and REFUTED, not
  confirmed** — worth stating plainly rather than only reporting results
  that confirmed expectations. The autoencoder did WORSE on
  `unusual_pair` specifically (1.4% recall vs. Isolation Forest's 5.7%),
  the opposite of what was predicted.

- **Full recall-by-type comparison**:

  | Anomaly type | Isolation Forest | Autoencoder |
  |---|---|---|
  | duplicate | 46.7% | **100%** |
  | rare_user | 12.5% | **100%** |
  | off_hours | 20.0% | **100%** |
  | threshold_avoid | **58.6%** | 40.0% |
  | round_dollar | **45.0%** | 22.5% |
  | unusual_pair | **5.7%** | 1.4% |

- **Investigated the actual mechanism behind this split, not just the
  numbers** — confirmed with direct measurements:
  - **`rare_user` is a -37.4 standard deviation outlier** (vs.
    `unusual_pair`'s -2.1 std devs from Week 3) — a completely different
    scale of "unusual." The autoencoder was never taught to reconstruct
    anything remotely close to this value, so reconstruction error is
    enormous and trivially separates it. Similarly, `duplicate_count` is
    nonzero for only **0.72% of all entries** (mean 0.0075) — any
    nonzero value is a massive deviation from an almost-constant
    feature, explaining the perfect duplicate recall.
  - **`round_dollar`/`threshold_avoid` are genuinely soft signals in
    continuous space** — confirmed **2.93% of NORMAL entries** land
    within $20 of a round thousand purely by chance (continuous lognormal
    amounts occasionally coincide near round numbers). "Roundness" isn't
    a hard binary distinction; it's a threshold rule, which trees can
    carve out exactly (explaining Isolation Forest's advantage here) but
    a smooth neural reconstruction has to approximate rather than assert
    precisely.
  - **The pattern**: Isolation Forest wins on *sharp, threshold-based*
    anomalies (trees split on exact values); the autoencoder wins on
    *extreme-magnitude deviations in low-variance features* (huge
    reconstruction error); **neither model handles a moderately-unusual
    signal that's diluted among many normal-looking features well** —
    `unusual_pair` is the weak point for both, for related but distinct
    underlying reasons.

- **Practical implication for Week 5**: this is a genuine complementary-
  strengths situation, not a "pick the better model" situation — an
  ensemble or a rule-based supplement specifically for account-pair
  rarity (which both models under-detect) is worth considering rather
  than deploying either model alone.

## Week 5: Ensemble + interpretation + investigation prioritization

- **Ensemble averaging underperformed the autoencoder alone — a real
  finding, not a bug**: simple mean-normalized averaging of both models'
  scores scored ROC-AUC 0.961 / PR-AUC 0.562, WORSE than the autoencoder
  by itself (0.971 / 0.632). Averaging isn't a free lunch — it uniformly
  dilutes the stronger model's signal with the weaker model's noise
  across the whole range, rather than intelligently combining their
  distinct strengths. Worth stating plainly: naive ensembling can make
  things worse, and this is a concrete, measured example of that, not
  just a caveat.
- **Logical-OR ensemble (flagged by either model) raised overall recall
  as expected (65.2%, vs. 32.5% IF alone / 57.3% AE alone) at a real
  precision cost (44.2%, vs. 57.3% for AE alone)** — a legitimate,
  usable tradeoff for a use case that prioritizes not missing anomalies
  over investigator time, but not a strictly better result in every
  dimension.
- **The unusual_pair gap was tested directly and did NOT close via
  ensembling — verified precisely, not just observed**: OR-ensemble
  recall on `unusual_pair` stayed at exactly 5.7%, identical to
  Isolation Forest alone. Directly confirmed why: the autoencoder's
  single `unusual_pair` catch was the exact same entry as one of
  Isolation Forest's 4 catches, not a new one — both models are failing
  on the SAME underlying entries for this pattern, not complementary
  ones, so no amount of combining scores can help here. **Practical
  conclusion: `unusual_pair` genuinely needs a different approach** — a
  dedicated rule (e.g., flag any account pair below a fixed frequency
  threshold, computed directly from Week 2's frequency table) rather
  than relying on either general-purpose anomaly model to find it
  organically.
- **Per-entry explanation built using feature z-scores, not SHAP** —
  deliberately, since SHAP doesn't have clean, fast support for
  autoencoder reconstruction-error models the way it does for trees;
  z-score deviation from the population mean works identically for
  both model types and matches how a human investigator naturally
  reasons about "how unusual is this value." Saved to
  `results/flagged_entries_explained.csv`.
- **A real limitation caught by actually reading the explanation output,
  not just generating it**: two flagged `round_dollar` entries showed
  `duplicate_count` as their top driving feature, which looked wrong at
  first glance. Investigated directly and confirmed: these are a genuine
  coincidental collision (`$50,000, mjones, Office Supplies Expense/Cash`
  drawn twice among the 80 `round_dollar` entries, purely by chance) —
  the synthetic generator's round-dollar amounts + normal pairs + users
  span only 6×11×8 = 528 possible combinations for 80 draws, making a
  low-probability repeat well within statistical expectation. The
  explanation is technically accurate (duplicate_count really is
  elevated) but potentially misleading about *why* without this context
  — worth documenting rather than treating the tool's output as
  self-evidently correct just because it ran without error.
- **Investigation prioritization**: simulated worklist sizes from 50 to
  1,000 entries, assuming a missed anomaly costs 20x an investigated
  entry (a stated, adjustable assumption, same framing style as the
  credit-risk project's FN-cost-ratio threshold selection). Lowest total
  cost lands at a **800-entry worklist**, catching 61.5% of true
  anomalies at 30.8% precision — a genuine, actionable recommendation
  for how large an investigation team's review queue should be, not just
  a model metric. **Honest nuance**: the cost curve actually plateaus
  rather than having a single sharp minimum — 1,000 entries ties exactly
  at the same total cost (3,880) as 800, since the extra 200 entries
  investigated cost as much as the extra anomalies they catch save. 800
  is reported as "the" recommendation because it's the smallest worklist
  that reaches the minimum (less analyst time for the same total cost),
  not because it's uniquely optimal — worth saying explicitly if this
  chart comes up in an interview, rather than overstating precision the
  underlying numbers don't actually have.
- Visualized as `results/eda_plots/worklist_cost_tradeoff.png` — total
  cost (declining, then flat) and precision (steadily declining) plotted
  together, with the recommended point marked directly on the chart.

## Project status

Weeks 1-5 complete: a verified-realistic synthetic dataset (Benford's
Law confirmed on the normal population), EDA with a fully-explained
Benford's-Law-violation finding (threshold-avoidance fraud forces a
digit-9 leading-digit spike), two structurally different unsupervised
models compared with a hypothesis that was tested and refuted rather
than just confirmed, a precisely-verified explanation of *why* each
model wins where it wins, an ensemble analysis that honestly reports
where combining models helped and where it didn't, transparent per-entry
explanations with a documented limitation caught by scrutinizing the
output rather than trusting it blindly, and a cost-justified
investigation worklist recommendation. Week 6 (Docker + AWS deployment)
remains, following the same pattern as the other two portfolio projects.

## Week 6: Deployment

- **A real pre-deployment gap caught before it caused confusion in AWS**:
  auditing the codebase before writing the Dockerfile revealed that only
  `anomaly_model_comparison.csv` was actually being uploaded to S3 — the
  generated dataset, all three EDA plots, the account-pair frequency
  table, `top_flagged_entries.csv`, `flagged_entries_explained.csv`,
  `worklist_sizing.csv`, and the worklist cost chart were never wired up
  at all. Since ECS Fargate's local filesystem disappears the moment a
  task stops, every one of these outputs would have been silently lost
  on first deployment — discovered only by reading the code directly,
  not by hitting the failure in AWS the way earlier bugs on the other
  two projects were found. Fixed by adding `upload_file()` calls to
  every script that produces an output (`generate_gl_data.py`,
  `explore_gl_data.py`, `model_isolation_forest.py`,
  `model_ensemble_interpret.py`), verified by running the entire
  pipeline locally with a fake `S3_BUCKET` set and confirming every
  expected `[s3_utils] WARNING: upload failed for ...` line appeared —
  proof each call site actually fires, without needing real AWS
  credentials to verify it.
- **Fixed the S3-prefix bug this time, rather than documenting it a third
  time**: both the credit-risk and forecasting projects flagged the same
  unresolved issue — `S3_PREFIX` only applies to uploads without an
  explicit `s3_key`, but every script in this portfolio always passes an
  explicit one, so the environment variable silently did nothing.
  Rather than repeat that pattern, every `s3_key` call in this project
  has `gl-anomaly-project/` baked directly into the string — verified
  directly via `grep` across every script to confirm all 10 upload call
  sites carry the correct prefix, not just assumed from the code
  looking right.
- **Genuinely simpler deployment story than the other two projects**:
  this pipeline generates its own synthetic dataset at runtime
  (`generate_gl_data.py`), so there's no `entrypoint.sh`, no large file
  to stage in S3 beforehand, and no `docker run -v ...` volume mount
  needed locally — the container is fully self-contained.
- **Infrastructure reused, not rebuilt**: the same ECS cluster
  (`ts-forecast-cluster`) and IAM roles (`ts-forecast-task-role`,
  `ecsTaskExecutionRole`) from the other two projects apply here
  unchanged — only a new ECR repository (`gl-anomaly-project`) was
  needed, since IAM roles and an ECS cluster aren't project-specific.
- **Every deployment lesson from the credit-risk project's debugging
  saga applied proactively here, before it could cause a repeat**:
  confirmed every script filename is exact lowercase before writing the
  Dockerfile (not after hitting a `ModuleNotFoundError` in a container),
  wrote the full 5-script CMD chain correctly the first time (not a
  stale partial pipeline discovered later), and the README explicitly
  documents "verify with full logs, not just exit code" and "double
  check the task role isn't accidentally the execution role" as
  standing instructions for this deployment, rather than lessons that
  had to be relearned.

## Project status

All six weeks complete. A statistically-verified synthetic dataset
(confirmed against real Benford's Law before trusting it), a
fully-explained anomaly-detection finding (threshold-avoidance fraud
forces a digit-9 Benford spike), two structurally different unsupervised
models compared with a hypothesis that was tested and refuted rather
than confirmed, a precise mechanistic explanation of why each model wins
where it does, an honest ensemble analysis reporting where combining
models helped and where it provably didn't, transparent per-entry
explanations with a documented and investigated limitation, a
cost-justified investigation worklist, and a deployment where every
lesson learned on the other two portfolio projects (case sensitivity,
stale CMD, IAM role mixups, S3 prefix namespacing, verifying with full
logs) was applied proactively rather than rediscovered the hard way.
This closes out the third portfolio project.





