# General Ledger Anomaly Detection

An unsupervised anomaly detection project on synthetic general ledger
data — Isolation Forest vs. an autoencoder, with a tested (and refuted)
hypothesis, an honest ensemble analysis, transparent per-entry
explanations, and a cost-justified investigation worklist, deployed and
verified live on AWS Fargate.

## Result

| Model | ROC-AUC | PR-AUC | Precision | Recall |
|---|---|---|---|---|
| Isolation Forest | 0.933 | 0.245 | 0.325 | 0.325 |
| **Autoencoder** | **0.971** | **0.632** | **0.573** | **0.573** |
| Ensemble (average) | 0.961 | 0.562 | 0.515 | 0.515 |
| Ensemble (OR) | 0.950 | 0.420 | 0.442 | 0.652 |

The autoencoder wins decisively on every headline metric. But the real
finding is in the breakdown by anomaly type:

| Anomaly type | Isolation Forest | Autoencoder |
|---|---|---|
| duplicate | 46.7% | **100%** |
| rare_user | 12.5% | **100%** |
| off_hours | 20.0% | **100%** |
| threshold_avoid | **58.6%** | 40.0% |
| round_dollar | **45.0%** | 22.5% |
| unusual_pair | **5.7%** | 1.4% |

**A hypothesis was tested and refuted, which led somewhere more useful
than confirmation would have.** After finding Isolation Forest struggled
specifically on `unusual_pair` (a rare account combination diluted among
9 otherwise-normal features), the natural prediction was that an
autoencoder — reconstructing all features jointly — would handle this
case better. It didn't; it did worse (1.4% vs. 5.7%). Investigating why
revealed a real, mechanistic split: **Isolation Forest wins on sharp,
threshold-like anomalies** (trees carve exact value cutoffs), while **the
autoencoder wins on extreme-magnitude deviations in low-variance
features** (`rare_user` is a -37.4 standard-deviation outlier vs.
`unusual_pair`'s -2.1 — a completely different scale of "unusual").
Neither model handles a moderately-unusual signal diluted among many
normal-looking features well — confirmed directly by checking that the
two models' rare catches on `unusual_pair` were literally the same
entries, not complementary ones, which is exactly why ensembling
provided zero benefit there specifically.

**Practical output**: a cost-justified 800-entry investigation worklist
(assuming a missed anomaly costs 20x an investigated one), transparent
per-entry explanations using feature z-scores (model-agnostic, unlike
SHAP which doesn't cleanly support autoencoders), and an honest
recommendation that `unusual_pair` fraud needs a dedicated rule rather
than relying on either general-purpose model to find it organically.

Full details — including a caught mistake in the interpretability output
itself (a coincidental data-collision, not a bug, investigated and
documented rather than assumed) — are in
[`notes.md`](notes.md).

## Why this project is different from the other two

Real, labeled GL fraud data isn't publicly available. This project
builds a realistic **synthetic dataset** with deliberately embedded
anomalies, verified against real statistical properties (Benford's Law)
before trusting it, rather than downloading a pre-labeled dataset. Because
the anomaly labels are known by construction (but hidden from every
model, exactly like the leakage columns in the credit-risk project), this
is a rare case where an unsupervised method can be evaluated with genuine
precision/recall — normally impossible in real unsupervised anomaly
detection.

## Project structure

```
gl-anomaly-project/
├── data/
│   ├── raw/                # synthetic GL data generated here (not downloaded)
│   └── processed/          # account-pair frequency lookup table
├── src/                    # all scripts, run from the project root
├── results/
│   └── eda_plots/           # Benford's Law, timing, account-pair, worklist charts
├── notebooks/               # optional space for interactive exploration
├── notes.md                  # full week-by-week write-up and findings
├── requirements.txt
├── Dockerfile
└── .dockerignore
```

## Local setup (no Docker)

1. Create and activate a virtual environment:
   ```
   python -m venv venv
   ```
   Windows Command Prompt: `venv\Scripts\activate`
   Windows PowerShell: `.\venv\Scripts\Activate.ps1`

2. Install dependencies:
   ```
   pip install -r requirements.txt
   ```
   `torch` is a large download (several hundred MB) — this is expected.

3. Run scripts from the project root, in order — note that **no dataset
   download is needed**; the first script generates its own data:
   ```
   python src/generate_gl_data.py
   python src/explore_gl_data.py
   python src/model_isolation_forest.py
   python src/model_autoencoder.py
   python src/model_ensemble_interpret.py
   ```
   Every filename here must be exact lowercase — a lesson learned the
   hard way on the credit-risk project, where a Windows/Linux
   case-sensitivity mismatch stayed invisible locally and broke
   immediately inside a (case-sensitive) Docker container.

## Running with Docker

1. Install Docker Desktop, then build the image from the project root:
   ```
   docker build -t gl-anomaly .
   ```

2. Run it — no volume mount needed, since the data is generated inside
   the container, not downloaded or read from your local disk:
   ```
   docker run gl-anomaly
   ```

3. To run a single script instead of the full pipeline:
   ```
   docker run gl-anomaly python src/model_ensemble_interpret.py
   ```

**Always test the full pipeline locally in Docker before deploying to
AWS.** This is the single step that would have caught both the
case-sensitivity bug and the stale-CMD bug on the credit-risk project
immediately, instead of after multiple confusing AWS debugging rounds.

## Optional: S3 uploads

`src/s3_utils.py` uploads every output (the generated dataset, all EDA
plots, model comparison results, flagged entries, worklist sizing) to
S3 — but only if `S3_BUCKET` is set. Every upload is explicitly
namespaced under `gl-anomaly-project/` in the bucket, baked directly
into each script's `s3_key` calls — fixing a bug that was left
unresolved in both of this portfolio's other two projects (relying on
an `S3_PREFIX` environment variable that silently does nothing when a
script passes an explicit `s3_key`, which every script here does).

To enable it:
```
# Linux/Mac
export S3_BUCKET=your-bucket-name

# Windows cmd
set S3_BUCKET=your-bucket-name
```
Or when running the container:
```
docker run -e S3_BUCKET=your-bucket-name gl-anomaly
```

## Deploying on AWS

This project reuses the same cluster and IAM roles already set up for
the other two portfolio projects — only a new ECR repository is needed.

1. **Push the image to ECR:**
   ```
   aws ecr create-repository --repository-name gl-anomaly-project
   aws ecr get-login-password | docker login --username AWS --password-stdin <account-id>.dkr.ecr.<region>.amazonaws.com
   docker tag gl-anomaly:latest <account-id>.dkr.ecr.<region>.amazonaws.com/gl-anomaly-project:latest
   docker push <account-id>.dkr.ecr.<region>.amazonaws.com/gl-anomaly-project:latest
   ```

2. **No data staging needed** — unlike the credit-risk project, there's
   no large file to upload to S3 first, since the pipeline generates its
   own dataset. Just make sure `S3_BUCKET` is set as an environment
   variable on the task definition, so results actually persist once the
   Fargate task's local disk disappears.

3. **Reuse the existing task role and execution role** from the
   forecasting/credit-risk projects (`ts-forecast-task-role` for S3
   access, `ecsTaskExecutionRole` for pulling the image and writing
   logs) — register the task definition directly via CLI JSON rather
   than the console wizard, and double check the **task role** field
   specifically isn't accidentally set to the execution role (an easy
   mix-up that cost real debugging time on the credit-risk project).

4. **Create the CloudWatch log group manually first**, if deploying to a
   new log group name that hasn't been used before:
   ```
   aws logs create-log-group --log-group-name /ecs/gl-anomaly-task
   ```

5. **Run the task, then verify with the FULL logs, not just the exit
   code** — a clean exit code alone does not prove every script actually
   ran; this is a directly learned lesson from this portfolio's own
   deployment history.

6. **Before rebuilding, double-check your local files actually match
   what you think they contain** — verified live on this exact project:
   the first deployment attempt showed a clean exit code and logs that
   *looked* complete, but the S3 upload path in the logs revealed the
   deployed image was running stale, pre-fix versions of five source
   files (confirmed with `findstr /s "upload_file" src\*.py`, which
   showed only 1 of the expected 5 files actually contained upload
   calls) — a zip-extraction issue, not a code defect. **The real
   verification that finally caught it was reading the actual S3 upload
   path in the logs character-by-character against what the fix should
   have produced**, not just checking that the pipeline completed.

## Notes

Full week-by-week reasoning, every verified finding, and the complete
mechanistic explanation for why each model wins where it wins, is in
[`notes.md`](notes.md).

## Project status

All six weeks complete and **verified live on AWS via a real S3
listing, not just a clean exit code**: a statistically-verified
synthetic dataset, a fully-explained Benford's Law finding, two
structurally different unsupervised models compared with a hypothesis
tested and refuted (not just confirmed), a precise mechanistic
explanation of each model's strengths, an honest ensemble analysis,
transparent explanations with a documented and investigated anomaly in
the interpretability output itself, a cost-justified investigation
worklist, and every one of the 10 expected S3 outputs confirmed present
and correctly namespaced under `gl-anomaly-project/` in the shared
bucket — including catching and fixing a stale-local-files deployment
issue along the way, verified by comparing the actual S3 path in the
CloudWatch logs against what the fix should have produced, not by
assuming success from a clean exit code.




