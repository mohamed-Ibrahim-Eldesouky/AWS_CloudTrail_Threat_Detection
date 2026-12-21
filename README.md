# AI-Powered AWS CloudTrail Threat Detection

Flags suspicious AWS CloudTrail events for a security analyst, using a supervised Random Forest and an Isolation Forest anomaly detector, with a Streamlit app and SHAP explanations.

> An alert is a lead to investigate, not proof of an attack. Scores are not calibrated probabilities. This is a course project, not a production detector.

## Features

- Upload CloudTrail JSON (or a ZIP holding one JSON) and score every event
- Evaluation on labeled files: precision, recall, F1, ROC/PR curves, per-scenario recall
- Live SHAP for any selected event (Random Forest)
- Rule-based notes for anomaly alerts

## Quick start

Python 3.12 is the tested version.

```bash
git clone <your-repo-url>
cd <repo-folder>
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/streamlit_app.py
```

Then upload a CloudTrail file in the sidebar. The dataset and demo events are not included in this repository (see Data).

## Results

Test set: 24,079 events (8 exact duplicates removed), 2,585 attacks, 10 scenarios, 7 of them absent from training.

| Model | Precision | Recall | F1 | False-alarm rate | Recall on unseen scenarios |
|---|---|---|---|---|---|
| Rule baseline | 0.37 | 0.24 | 0.29 | 4.9% | 0.3% |
| Random Forest (tuned) | 0.95 | 0.25 | 0.40 | 0.2% | 0.8% |
| Isolation Forest (tuned) | 0.39 | 0.82 | 0.53 | 15.3% | 78.1% |

![Global SHAP importance](assets/fig_shap_global.png)

## Limitations

- One controlled AWS deployment; training attacks are mostly one scenario (mass `GetObject`).
- The Random Forest misses almost all new attack types. The Isolation Forest raises many false alarms.
- Labels were assigned by time window. Some attack-labeled events are AWS log delivery, and some benign-labeled bursts from the attacker's user and IP may be attack setup or clean-up (not verified).
- The test file was evaluated once in an earlier version, so it is not a pristine hold-out.
- Isolation Forest tuning and threshold use attack labels.
- Per-minute features use the whole minute, so real-time use would need a trailing window.

## Data

[Cloud Log Sampling: A Labeled AWS CloudTrail Dataset](https://github.com/ArielCyber/cloud_log_sampling), Ariel Cyber Innovation Center, 2026. No license file was found in that repository, so the data is not redistributed here.

To reproduce, open `AWS_CloudTrail_Threat_Detection.ipynb` in Google Colab, choose Run all, and upload `base_a.zip`, `train_labeled_a.zip` and `labeled_cloudtrail_a.zip`.


## Explainable AI

We use SHAP to explain the Random Forest. Each feature gets a value: positive pushes the score toward "attack", negative pushes it away.

**Global explanation.** The model relies mostly on the event name, identity type, event source, user agent family and number of buckets per minute.

![Global SHAP importance](assets/fig_shap_global.png)

**Local explanation.** In the app, choose an event under "Explain one event" to see which features raised or lowered its score.

**Is it reasonable?** Partly. Many buckets per minute is a meaningful warning sign. Heavy reliance on event name and identity type suggests the model learned the shape of the training attack, which helps explain why it misses new attack types.

**Limits.**
- SHAP describes the model, not the cause of an event.
- The Isolation Forest has no SHAP explanation. Its "why" notes are hand-written rules.
  
## Project structure

```
app/                Streamlit app
src/                feature engineering and inference
models/             fitted pipelines and thresholds
streamlit_results/  evaluation results exported by the notebook
assets/             figures
```

Only load `.joblib` files you trust: they can run code when loaded.
