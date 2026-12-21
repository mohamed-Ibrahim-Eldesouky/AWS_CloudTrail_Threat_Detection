# AI-Powered AWS CloudTrail Threat Detection

Flags suspicious AWS CloudTrail events for a security analyst. An alert is a **lead to investigate, not proof of an attack**, and the scores are model scores, **not probabilities**.

- **Notebook:** `AWS_CloudTrail_Threat_Detection.ipynb` (problem, cleaning, EDA, preprocessing, models and tuning, evaluation, SHAP, saving the models).
- **App:** `app/streamlit_app.py` (live detection on any uploaded CloudTrail file).
- **Demo:** see `DEMO_SCRIPT.md`.

## Results (test file: 24,079 events after removing 8 exact duplicates, 2,585 attacks, 10 scenarios; 7 never seen in training)

| Model | Precision | Recall | F1 | False-alarm rate | ROC-AUC | Recall on seen scenarios | Recall on UNSEEN scenarios |
|---    |      ---|---|---|---|---|---|---                                                                         |
| Rule baseline (GetObject and rate) | 0.372 | 0.243 | 0.294 | 4.9% | - | 0.924 | 0.003 |
| Random Forest, tuned (shipped) | 0.947 | 0.250 | 0.395 | 0.2% | 0.961 | 0.933 | 0.008 |
| Isolation Forest, tuned (shipped) | 0.391 | 0.817 | 0.529 | 15.3% | 0.944 | 0.919 | 0.781 |
| Either detector (RF or IF) | 0.391 | 0.825 | 0.531 | 15.4% | 0.950 | 0.933 | 0.786 |

How to read it:
- The supervised model learned the one attack present in training (mass `GetObject`). It is precise but almost blind to new attacks.
- The anomaly detector finds most mass Put/Delete attacks on several buckets, but it also raises many false alarms on heavy, legitimate Put/Delete automation by one IAM user.
- Nobody detects `MassDeleteSingleBucket`, `FullPersistenceCreationChain` or `RootFederationTokenGeneration`. Unseen API names (for example `CreateAccessKey`, `DeleteTrail`) are not flagged either: the encoder ignores categories it did not see in training. The app lists them in a warning.
- Accuracy is not used for judging: predicting "all normal" already gives 89.3%.
- The test file was evaluated once during an earlier version of the project, so it is not a pristine hold-out.

## Run the app locally (Windows PowerShell)

Use **Python 3.10 to 3.12** (the saved models need `scikit-learn==1.6.1`, which has no wheels for newer Python).

```powershell
cd project
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install --only-binary=:all: -r requirements.txt
streamlit run app/streamlit_app.py
```

macOS / Linux: `python3.12 -m venv .venv && source .venv/bin/activate`, then the same `pip` and `streamlit` commands.

If scikit-learn reports a pickle or version error, you are on the wrong version. Reinstall `scikit-learn==1.6.1`, or re-run the notebook on your machine and keep the new `models/` folder.

## Using the app

1. Upload CloudTrail JSON (`{"Records": [...]}` or a bare list), or a ZIP holding one JSON. Or press **Use demo events**.
2. If the events have no `should_sample` field, you can add a labels CSV (`eventID` plus a label column) in the second upload box.
3. With labels, the evaluation tabs are recomputed from your file. Without them they show the saved notebook results.
4. At the bottom, **Explain one event** shows live SHAP for the Random Forest. The notes on anomaly alerts are hand-written rules, not an explanation of the Isolation Forest.

Per-minute features count only the events in the uploaded file, so a small extract can score differently from the full log.

## Data

**Source:** Ariel Cyber Innovation Center, *Cloud Log Sampling: A Labeled AWS CloudTrail Dataset* (2026): https://github.com/ArielCyber/cloud_log_sampling

Real, system-generated CloudTrail events from one controlled three-tier AWS deployment (CloudFront/WAF, EC2, RDS/Redis, S3, DynamoDB, SQS, Lambda). Benign traffic comes from a load generator with four user personas; 10 attack scenarios were executed against the same environment. Every record has `should_sample` (true = attack) and attack records also have `attack_name`. Identifiers are anonymized by the authors.

**Download** (about 100 MB, not included in this project):
1. Open the repository link above, or run `git clone https://github.com/ArielCyber/cloud_log_sampling`.
2. Take `TrainOn/base_a.zip` and `TrainOn/train_labeled_a.zip`, and `labeled_cloudtrail_a.zip` from the `TestOn/` folder. Keep the ZIP files zipped: the notebook reads them directly.

| File | Events | Attacks | Scenarios |
|---|---|---|---|
| base_a (benign only) | 16,495 (9 exact duplicates removed in the notebook) | 0 | - |
| train_labeled_a | 4,216 | 541 | 3 (519 are MassGetMultipleBuckets) |
| labeled_cloudtrail_a (test) | 24,087 (8 duplicate eventIDs, kept) | 2,585 | 10 |

All counts were checked against the real files and against the repository page. Seven of the ten attack scenarios exist only in the test file. The authors state that the training attacks were recorded separately and merged with benign traffic afterwards, while in the test file benign and attack activity ran concurrently, so the two files differ in how they were produced.

The repository has no licence file, so **do not redistribute the data**, which includes `data/demo_events.json`. If you use the dataset, cite it:

> Cloud Log Sampling Dataset, Ariel Cyber Innovation Center, 2026. https://github.com/ArielCyber/cloud_log_sampling

The training file and the test file share no `eventID`.

## Reproduce the experiment

1. Open the notebook in Google Colab (File > Upload notebook) and choose Runtime > Run all (about 3 to 5 minutes).
2. Upload the three ZIP files when asked. The random seed is fixed (`SEED = 42`).
3. The notebook writes `models/pipeline.joblib`, `models/iforest.joblib`, `models/baseline_stats.json` and `models/config.json`. Download that folder and the exported CSV files into `models/` and `streamlit_results/` of this project.
4. Check the Colab scikit-learn version with `pip show scikit-learn` and install the same version locally.

Only load `.joblib` files you created yourself: joblib files are pickles and can run code when loaded.

## Layout

```
app/streamlit_app.py     Streamlit app (live inference + evaluation)
src/features.py          feature engineering used by the app (same logic as the notebook)
src/infer.py             raw CloudTrail -> scored events
src/data.py              zip loader (the notebook holds its own copy of the loader and features)
models/                  fitted pipelines, thresholds, benign baseline
streamlit_results/       evaluation CSVs exported from the notebook
assets/                  notebook figures
data/demo_events.json    small demo input (do not redistribute)
AWS_CloudTrail_Threat_Detection.ipynb
DEMO_SCRIPT.md
requirements.txt
```

## Known limitations

- Single controlled deployment; training has effectively one attack type, so generalisation to new attacks is weak for the supervised model.
- Isolation Forest threshold comes from validation data that contain only the seen attack type; its false-alarm rate rose from 9% (validation, earlier run) to 15.3% on test.
- About 4% of test attacks have exactly the same features as benign events, a ceiling for event-level detection.
- Scenario recalls on 1 to 25 events (for example `RootFederationTokenGeneration`, 1 event) are unstable.
- Training attacks were recorded separately and merged with benign traffic, while the test attacks ran concurrently with benign traffic (per the dataset authors), so train and test are not produced the same way.
- Low-volume privilege-escalation or logging-tampering calls need rules on rare API names; the current features are rate-based.
- Attack labels were assigned by time window: some are `AWSService` log delivery.
- Most IAM-user false alarms come from the same user and IP as the attacks, just before or after labelled scenarios. They may be attack setup and clean-up (not verified). Labels were not changed.
- Isolation Forest tuning and threshold use attack labels. Per-minute counts look at the whole minute, including later events.
