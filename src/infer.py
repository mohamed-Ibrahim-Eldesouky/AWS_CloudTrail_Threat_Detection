"""Inference used by the Streamlit app. One call: raw CloudTrail records -> scored events."""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import numpy as np, pandas as pd, joblib
from features import build_features, CAT_COLS, NUM_BASE, NUM_BEHAVIOR, validate_raw

ROOT = Path(__file__).resolve().parent.parent
_cache = {}

def load_models():
    if not _cache:
        _cache["rf"] = joblib.load(ROOT / "models/pipeline.joblib")
        _cache["if"] = joblib.load(ROOT / "models/iforest.joblib")
        _cache["base"] = json.load(open(ROOT / "models/baseline_stats.json"))
    return _cache

def parse_upload(text):
    """Accepts {'Records': [...]} or a bare list. Raises ValueError with a clear message."""
    if not text or not text.strip():
        raise ValueError("The file is empty.")
    try:
        payload = json.loads(text)
    except json.JSONDecodeError as e:
        raise ValueError(f"The file is not valid JSON ({e}).")
    recs = payload.get("Records") if isinstance(payload, dict) else payload
    if not isinstance(recs, list) or len(recs) == 0:
        raise ValueError("No CloudTrail records found (expected a non-empty 'Records' list).")
    return pd.json_normalize(recs)

def _reasons(row, base):
    r = []
    if base["name_count"].get(row["eventName"], 0) == 0:
        r.append(f"API call '{row['eventName']}' never appears in the benign baseline")
    p99 = base["rate_p99"].get(row["eventName"], base["rate_p99_all"])
    if row["epm_ident_name"] >= max(p99, 10):
        r.append(f"{int(row['epm_ident_name'])} '{row['eventName']}' calls in one minute by the same identity "
                 f"(benign 99th percentile for this call: {p99:.0f})")
    if row["buckets_per_min"] >= 3:
        r.append(f"touches {int(row['buckets_per_min'])} different buckets within a minute")
    if row["ip_kind"] == "public" and row["identity_type"] == "AssumedRole":
        r.append("assumed role used from a public IP address")
    return r

def score(raw):
    m = load_models()
    validate_raw(raw)
    X = build_features(raw)
    rf, iso = m["rf"], m["if"]
    s_rf = rf["pipeline"].predict_proba(X)[:, 1]
    s_if = -iso["model"].score_samples(iso["prep"].transform(X))
    out = X.copy()
    out["time"] = pd.to_datetime(raw["eventTime"], utc=True).values
    out["rf_score"] = s_rf; out["anomaly_score"] = s_if
    out["rf_alert"] = s_rf >= rf["threshold"]; out["if_alert"] = s_if >= iso["threshold"]
    out["suspicious"] = out.rf_alert | out.if_alert
    out["why"] = [("; ".join(_reasons(r, m["base"])) or "no simple rule applies")
                  if r["suspicious"] else "" for _, r in out.iterrows()]
    cats = rf["pipeline"].named_steps["prep"].named_transformers_["cat"].categories_
    unknown = []
    for col, known in zip(CAT_COLS, cats):
        new = sorted(set(X[col]) - set(known))
        if new: unknown.append((col, new))
    return out, unknown

def explain(rows):
    """SHAP values of the Random Forest for one scored event, summed back to the input features."""
    import shap
    m = load_models()
    pipe = m["rf"]["pipeline"]
    prep, clf = pipe.named_steps["prep"], pipe.named_steps["clf"]
    if "explainer" not in m:
        m["explainer"] = shap.TreeExplainer(clf)
    cols = CAT_COLS + NUM_BASE + NUM_BEHAVIOR
    v = m["explainer"].shap_values(prep.transform(rows[cols]))
    v = v[1][0] if isinstance(v, list) else (v[0, :, 1] if v.ndim == 3 else v[0])
    total = dict.fromkeys(cols, 0.0)
    for name, x in zip(prep.get_feature_names_out(), v):
        name = name.split("__", 1)[1]
        key = next(c for c in cols if name == c or (c in CAT_COLS and name.startswith(c + "_")))
        total[key] += float(x)
    s = pd.Series(total)
    return s.reindex(s.abs().sort_values(ascending=False).index)
