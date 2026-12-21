import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from sklearn.metrics import (average_precision_score, f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))
from infer import parse_upload, score, explain

st.set_page_config(page_title="AWS CloudTrail Threat Detection", layout="wide")
st.title("AWS CloudTrail Threat Detection")
st.caption("Alerts are indicators for investigation, not proof of an attack. "
           "Scores are model scores, not calibrated probabilities.")

RESULTS_DIR = ROOT / "streamlit_results"
ASSETS = ROOT / "assets"
DEMO_PATH = ROOT / "data/demo_events.json"
TRAIN_SCENARIOS = {"AnonymousS3Calls", "MassGetMultipleBuckets", "MassGetSingleBucket"}  # attacks present in the training file
POSITIVE = {"1", "true", "anomaly", "attack", "malicious", "yes", "suspicious"}
LABEL_COLS = ["label", "is_anomaly", "anomaly", "is_attack", "attack", "should_sample", "y", "ground_truth"]


# ---------------------------------------------------------
# 1. Saved notebook results (training-time evidence)
# ---------------------------------------------------------
@st.cache_data
def load_results(filename):
    p = RESULTS_DIR / filename
    return pd.read_csv(p) if p.exists() else None

saved_test = load_results("test_results.csv")
TEST_EVENTS = 24079
if saved_test is not None and "TN" not in saved_test.columns and {"TP", "FP", "FN"}.issubset(saved_test.columns):
    saved_test["TN"] = TEST_EVENTS - saved_test["TP"] - saved_test["FP"] - saved_test["FN"]
validation = load_results("validation_results.csv")
saved_scen = load_results("per_scenario_results.csv")
saved_curves = load_results("curve_points.csv")
tuning = load_results("tuning_results.csv")
folds = load_results("cv_folds.csv")
cleaning = load_results("cleaning_before_after.csv")
groupby_df = load_results("groupby_by_label.csv")
local_xai = load_results("local_xai_cases.csv")


# ---------------------------------------------------------
# 2. Sidebar and input
# ---------------------------------------------------------
with st.sidebar:
    st.header("Input")
    up = st.file_uploader("CloudTrail JSON or ZIP with one JSON", type=["json", "zip"])
    use_demo = st.button("Use demo events")
    lab_up = st.file_uploader("Labels CSV (optional: eventID + label column)", type=["csv"])
    st.markdown("**Detectors**\n"
                "- *Known-pattern* (Random Forest): learned from labeled attacks.\n"
                "- *Anomaly* (Isolation Forest): trained on benign activity only; "
                "can flag unseen behaviour but also unusual benign activity.")

text, source = None, None
if up is not None:
    data, source = up.getvalue(), up.name
    if up.name.lower().endswith(".zip"):
        try:
            with zipfile.ZipFile(io.BytesIO(data)) as z:
                names = [n for n in z.namelist() if n.lower().endswith(".json")]
                if len(names) != 1:
                    raise ValueError("the ZIP must hold exactly one JSON file")
                data = z.read(names[0])
        except Exception as e:
            st.error(f"Cannot read the ZIP file: {e}")
            data = None
    text = data.decode("utf-8", errors="replace") if data is not None else None
elif use_demo or st.session_state.get("demo"):
    st.session_state["demo"] = True
    text, source = DEMO_PATH.read_text(), "demo_events.json"


@st.cache_data(show_spinner="Scoring events with both models...")
def run_scoring(txt):
    raw = parse_upload(txt)
    n0 = len(raw)
    if raw.shape[1]:
        raw = raw[~raw.astype(str).duplicated()].reset_index(drop=True)
    res, unknown = score(raw)
    meta = raw[[c for c in ["eventID", "should_sample", "attack_name"] if c in raw.columns]].copy()
    notes = []
    if n0 > len(raw):
        notes.append(f"Removed {n0 - len(raw)} exact duplicate events.")
    if "userIdentity.type" not in raw.columns:
        notes.append("No userIdentity.type in this file: identity is treated as Unknown, so scores are less reliable.")
    if len(raw) < 500:
        notes.append("Small file: per-minute counts only see the events uploaded, so results can differ from the full log.")
    return res, unknown, meta, notes


def to_binary(s):
    return s.astype(str).str.strip().str.lower().isin(POSITIVE).astype(int)


res, unknown, meta, notes, labels, label_src = None, [], None, [], None, None
if text is not None:
    try:
        res, unknown, meta, notes = run_scoring(text)
    except ValueError as e:
        st.error(f"Cannot process input: {e}")
    except Exception as e:
        st.error(f"Unexpected problem while scoring: {type(e).__name__}: {e}")

if res is not None:
    if "should_sample" in meta.columns:
        labels = to_binary(meta["should_sample"]).values
        label_src = f"`should_sample` column inside {source}"
    elif lab_up is not None:
        try:
            lab = pd.read_csv(lab_up)
            lab.columns = [c.strip() for c in lab.columns]
            idc = next((c for c in lab.columns if c.lower() in ("eventid", "event_id")), None)
            lc = next((c for c in lab.columns if c.lower() in LABEL_COLS), None)
            if idc is None or lc is None or "eventID" not in meta.columns:
                st.error(f"Labels CSV needs an eventID column and one of {LABEL_COLS}. Found: {list(lab.columns)}")
            else:
                m = dict(zip(lab[idc].astype(str), to_binary(lab[lc])))
                ids = meta["eventID"].astype(str)
                hit = ids.isin(m.keys())
                if hit.mean() < 0.5:
                    st.error(f"Only {hit.mean():.0%} of events match the labels file by eventID.")
                else:
                    labels = ids.map(m).fillna(0).astype(int).values
                    label_src = f"{lab_up.name} (matched {int(hit.sum())}/{len(meta)} events by eventID)"
        except Exception as e:
            st.error(f"Could not read the labels file: {e}")
    if labels is not None and (labels.sum() == 0 or labels.sum() == len(labels)):
        st.warning("Labels contain only one class: metrics are not defined. Showing saved notebook results.")
        labels = None


# ---------------------------------------------------------
# 3. Live evaluation on the uploaded file
# ---------------------------------------------------------
def evaluate(y, res, meta):
    models = {
        "Random Forest": (res.rf_alert.values, res.rf_score.values),
        "Isolation Forest": (res.if_alert.values, res.anomaly_score.values),
        "Either (RF or IF)": (res.suspicious.values, np.maximum(res.rf_score.values, res.anomaly_score.values)),
    }
    has_scen = "attack_name" in meta.columns
    scen = meta["attack_name"].fillna("benign").values if has_scen else None
    seen = np.isin(scen, list(TRAIN_SCENARIOS)) if has_scen else None
    rows, curves = [], []
    for name, (pred, sc) in models.items():
        pred = pred.astype(int)
        tp = int(((pred == 1) & (y == 1)).sum()); fp = int(((pred == 1) & (y == 0)).sum())
        fn = int(((pred == 0) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
        row = {"model": name, "accuracy": (tp + tn) / len(y),
               "precision": precision_score(y, pred, zero_division=0),
               "recall": recall_score(y, pred, zero_division=0),
               "f1": f1_score(y, pred, zero_division=0),
               "fpr": fp / (fp + tn) if fp + tn else np.nan,
               "roc_auc": roc_auc_score(y, sc), "pr_auc": average_precision_score(y, sc),
               "TP": tp, "FP": fp, "FN": fn, "TN": tn}
        if has_scen:
            a_seen, a_unseen = (y == 1) & seen, (y == 1) & ~seen
            row["recall_seen_scen"] = pred[a_seen].mean() if a_seen.any() else np.nan
            row["recall_UNSEEN_scen"] = pred[a_unseen].mean() if a_unseen.any() else np.nan
        rows.append(row)
        f, t, _ = roc_curve(y, sc)
        curves.append(pd.DataFrame({"model": name, "curve": "ROC", "x": f, "y": t}))
        p, r, _ = precision_recall_curve(y, sc)
        curves.append(pd.DataFrame({"model": name, "curve": "PR", "x": r, "y": p}))
    test_df = pd.DataFrame(rows).round(4)
    scen_df = None
    if has_scen:
        d = pd.DataFrame({"scenario": scen, "y": y, "RF_recall": res.rf_alert.values.astype(int),
                          "IF_recall": res.if_alert.values.astype(int), "either_recall": res.suspicious.values.astype(int)})
        d = d[d.y == 1]
        scen_df = (d.groupby("scenario").agg(events=("y", "size"), RF_recall=("RF_recall", "mean"),
                                             IF_recall=("IF_recall", "mean"), either_recall=("either_recall", "mean"))
                   .round(3).reset_index())
        scen_df.insert(2, "seen_in_train", scen_df["scenario"].isin(TRAIN_SCENARIOS))
    return test_df, pd.concat(curves, ignore_index=True), scen_df


live = labels is not None
if live:
    test_df, curves, scen_df = evaluate(labels, res, meta)
    if scen_df is None:
        scen_df = saved_scen
        scen_note = "Attack scenarios: the uploaded data has no `attack_name`, so saved notebook results are shown here."
    else:
        scen_note = None
else:
    test_df, curves, scen_df, scen_note = saved_test, saved_curves, saved_scen, None


# ---------------------------------------------------------
# 4. Plot helpers
# ---------------------------------------------------------
def plot_confusion_matrix(tp, fp, fn, tn, title):
    matrix = [[tn, fp], [fn, tp]]
    fig, ax = plt.subplots(figsize=(5, 4))
    image = ax.imshow(matrix)
    ax.set_title(title); ax.set_xlabel("Predicted label"); ax.set_ylabel("Actual label")
    ax.set_xticks([0, 1]); ax.set_xticklabels(["Normal", "Attack"])
    ax.set_yticks([0, 1]); ax.set_yticklabels(["Normal", "Attack"])
    for i in range(2):
        for j in range(2):
            ax.text(j, i, f"{matrix[i][j]:,}", ha="center", va="center", fontsize=13, color="white")
    fig.colorbar(image, ax=ax); fig.tight_layout()
    return fig


def plot_roc_pr(curves, model_name, curve_type):
    data = curves[(curves["model"] == model_name) & (curves["curve"] == curve_type)].sort_values("x")
    if data.empty:
        return None
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(data["x"], data["y"], label=model_name)
    if curve_type == "ROC":
        ax.plot([0, 1], [0, 1], linestyle="--", label="Random classifier")
        ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate"); ax.set_title("ROC Curve")
    else:
        ax.set_xlabel("Recall"); ax.set_ylabel("Precision"); ax.set_title("Precision-Recall Curve")
    ax.legend(); ax.grid(alpha=0.3); fig.tight_layout()
    return fig


def metric_bar(data, metric, title):
    if data is None or not {"model", metric}.issubset(data.columns):
        return
    cd = data[["model", metric]].dropna()
    if cd.empty:
        return
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.bar(cd["model"], cd[metric]); ax.set_title(title); ax.set_ylabel(metric)
    ax.tick_params(axis="x", rotation=35); ax.grid(axis="y", alpha=0.3); fig.tight_layout()
    st.pyplot(fig); plt.close(fig)


# ---------------------------------------------------------
# 5. Dashboard
# ---------------------------------------------------------
st.header("Model Evaluation Dashboard")
if live:
    st.success(f"Evaluation tabs are computed NOW from the uploaded file ({len(labels):,} events, "
               f"{int(labels.sum()):,} attacks). Labels: {label_src}.")
else:
    msg = "Showing saved notebook results (test file evaluated during training). "
    if res is not None:
        msg += "The uploaded file has no labels: add `should_sample` to the JSON or a labels CSV in the sidebar to evaluate it."
    else:
        msg += "Upload a labeled CloudTrail JSON to evaluate it live."
    st.info(msg)

TRAIN_NOTE = "Training-time evidence from the notebook. It cannot be recomputed from an uploaded test file."

tabs = st.tabs(["Overview", "Confusion Matrix", "ROC & PR Curves", "Attack Scenarios",
                "Model Tuning", "Cross-Validation", "Cleaning Evidence", "GroupBy Evidence",
                "Local XAI", "Notebook Figures"])

# ----- Overview -----
with tabs[0]:
    st.subheader("Final Test Performance" + (" (uploaded file)" if live else " (saved)"))
    if test_df is not None:
        st.dataframe(test_df, width="stretch", hide_index=True)
        cols = [c for c in ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"] if c in test_df.columns]
        sel = st.selectbox("Select metric", cols)
        metric_bar(test_df, sel, f"Model Comparison - {sel}")
        if {"model", "recall_seen_scen", "recall_UNSEEN_scen"}.issubset(test_df.columns):
            st.markdown("### Seen vs Unseen Attack Recall")
            st.bar_chart(test_df.set_index("model")[["recall_seen_scen", "recall_UNSEEN_scen"]])
        st.info("Accuracy alone is misleading on imbalanced data. Read precision, recall, F1, PR-AUC and the false-alarm rate together.")
    if validation is not None:
        st.divider()
        st.subheader("Validation Performance (saved, training-time)")
        st.dataframe(validation, width="stretch", hide_index=True)
        for m_, t_ in [("f1", "Validation F1 Score"), ("roc_auc", "Validation ROC-AUC"), ("pr_auc", "Validation PR-AUC")]:
            metric_bar(validation, m_, t_)

# ----- Confusion -----
with tabs[1]:
    st.subheader("Confusion Matrix" + (" (uploaded file)" if live else " (saved test)"))
    st.markdown("- **TP:** attack detected. **FP:** normal event flagged. **FN:** attack missed. **TN:** normal event passed.")
    if test_df is not None and {"model", "TP", "FP", "FN", "TN"}.issubset(test_df.columns):
        pick = st.selectbox("Select model", test_df["model"].astype(str).tolist(), key="cm_model")
        row = test_df[test_df["model"].astype(str) == pick].iloc[0]
        fig = plot_confusion_matrix(int(row["TP"]), int(row["FP"]), int(row["FN"]), int(row["TN"]), f"{pick} - Confusion Matrix")
        st.pyplot(fig); plt.close(fig)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("True Positives", f"{int(row['TP']):,}"); c2.metric("False Positives", f"{int(row['FP']):,}")
        c3.metric("False Negatives", f"{int(row['FN']):,}"); c4.metric("True Negatives", f"{int(row['TN']):,}")
    if validation is not None and not live:
        st.divider(); st.subheader("Validation Confusion Matrix (saved)")
        pv = st.selectbox("Select validation model", validation["model"].astype(str).tolist(), key="val_cm")
        r = validation[validation["model"].astype(str) == pv].iloc[0]
        fig = plot_confusion_matrix(int(r["tp"]), int(r["fp"]), int(r["fn"]), int(r["tn"]), f"{pv} - Validation")
        st.pyplot(fig); plt.close(fig)

# ----- ROC / PR -----
with tabs[2]:
    st.subheader("ROC Curve & Precision-Recall Curve" + (" (uploaded file)" if live else " (saved)"))
    if curves is not None and {"model", "curve", "x", "y"}.issubset(curves.columns):
        models_ = curves["model"].dropna().unique().tolist()
        selected = st.selectbox("Select model", models_)
        left, right = st.columns(2)
        for col, kind in [(left, "ROC"), (right, "PR")]:
            with col:
                st.markdown(f"### {'ROC' if kind == 'ROC' else 'Precision-Recall'} Curve")
                fig = plot_roc_pr(curves, selected, kind)
                if fig is None:
                    st.warning(f"{kind} points not available.")
                else:
                    st.pyplot(fig); plt.close(fig)
        if live:
            st.markdown("### All models on this file")
            fig, ax = plt.subplots(figsize=(6, 4))
            for m_ in models_:
                d = curves[(curves.model == m_) & (curves.curve == "ROC")].sort_values("x")
                ax.plot(d.x, d.y, label=m_)
            ax.plot([0, 1], [0, 1], "--", color="grey"); ax.legend(); ax.grid(alpha=.3)
            ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
            st.pyplot(fig); plt.close(fig)
    else:
        st.warning("No curve data available.")

# ----- Scenarios -----
with tabs[3]:
    st.subheader("Per-Attack Scenario Analysis" + (" (uploaded file)" if live and not scen_note else " (saved)"))
    if scen_note:
        st.info(scen_note)
    if scen_df is not None:
        st.dataframe(scen_df, width="stretch", hide_index=True)
        score_cols = [c for c in scen_df.columns if c not in ["scenario", "events", "seen_in_train"]]
        if "scenario" in scen_df.columns and score_cols:
            st.markdown("### Scenario Recall Heatmap")
            hm = scen_df.set_index("scenario")[score_cols].apply(pd.to_numeric, errors="coerce")
            fig, ax = plt.subplots(figsize=(10, max(4, len(hm) * 0.45)))
            im = ax.imshow(hm.fillna(0).values, aspect="auto", vmin=0, vmax=1)
            ax.set_xticks(range(len(score_cols))); ax.set_xticklabels(score_cols, rotation=30, ha="right")
            ax.set_yticks(range(len(hm.index))); ax.set_yticklabels(hm.index); ax.set_title("Recall by Attack Scenario")
            for i in range(len(hm)):
                for j in range(len(score_cols)):
                    v = hm.iloc[i, j]
                    if pd.notna(v):
                        ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=8)
            fig.colorbar(im, ax=ax, label="Recall"); fig.tight_layout()
            st.pyplot(fig); plt.close(fig)
        st.caption("Scenario recall is evaluated separately for each attack scenario. Scenarios with very few events are unstable.")

# ----- Training-time tabs (saved) -----
with tabs[4]:
    st.subheader("Hyperparameter Tuning"); st.caption(TRAIN_NOTE)
    if tuning is not None:
        st.dataframe(tuning, width="stretch", hide_index=True)
        if {"model", "default_cv_ap", "tuned_cv_ap"}.issubset(tuning.columns):
            st.markdown("### Default vs Tuned CV Average Precision")
            st.bar_chart(tuning.set_index("model")[["default_cv_ap", "tuned_cv_ap"]])
        if "best_params" in tuning.columns:
            for _, r in tuning.iterrows():
                with st.expander(str(r["model"])):
                    st.code(str(r["best_params"]), language="python")

with tabs[5]:
    st.subheader("Grouped Cross-Validation"); st.caption(TRAIN_NOTE)
    if folds is not None:
        st.dataframe(folds, width="stretch", hide_index=True)
        if {"fold", "validation_events", "validation_attacks"}.issubset(folds.columns):
            st.bar_chart(folds.set_index("fold")[["validation_events", "validation_attacks"]])
        st.caption("Each validation fold holds out complete 5-minute blocks, so events from one block are never split between training and validation.")

with tabs[6]:
    st.subheader("Before / After Cleaning"); st.caption(TRAIN_NOTE)
    if cleaning is not None:
        st.dataframe(cleaning, width="stretch", hide_index=True)
        long = cleaning.melt(id_vars="file", value_vars=["rows_before", "rows_after"], var_name="stage", value_name="rows")
        st.bar_chart(long.pivot(index="file", columns="stage", values="rows"))
        st.markdown("- **3 + 12 missing `userIdentity.type`** filled with `Unknown` (no row deleted).\n"
                    "- **9 true duplicates** in `base_a` (same `eventID`, identical in every column) removed: 16,495 to 16,486.\n"
                    "- **Repeated legitimate calls and outliers kept**: the call rate is the signal that separates attacks.")

with tabs[7]:
    st.subheader("GroupBy: behavioural features by label (train)"); st.caption(TRAIN_NOTE)
    if groupby_df is not None:
        st.dataframe(groupby_df, width="stretch", hide_index=True)
        med = groupby_df.set_index("attack")[[c for c in groupby_df.columns if c.endswith("_median")]].rename(columns=lambda c: c.replace("_median", ""))
        med.index = ["normal", "attack"]
        st.bar_chart(med.T)
        if live:
            st.markdown("### Same GroupBy on the uploaded file")
            g = res.assign(attack=np.where(labels == 1, "attack", "normal")).groupby("attack")[
                ["epm_ident", "epm_ident_name", "buckets_per_min", "names_per_min"]].agg(["median", "mean", "max"]).round(1)
            st.dataframe(g, width="stretch")

with tabs[8]:
    st.subheader("Local explanations (SHAP, tuned Random Forest)")
    st.caption("Three saved cases from the notebook. For your own events use 'Explain one event' at the bottom of the page.")
    if local_xai is not None:
        pick = st.selectbox("Case", local_xai["case"].tolist())
        r = local_xai[local_xai["case"] == pick].iloc[0]
        a, b, c, d = st.columns(4)
        a.metric("Event", r["event"]); b.metric("Identity", r["identity"])
        c.metric("RF score", f"{r['rf_score']:.3f}"); d.metric("Anomaly score", f"{r['anomaly_score']:.3f}")
        st.write(f"**Ground truth:** {r['truth']}")
        pairs = [x.strip().rsplit("=", 1) for x in r["rf_shap_top4"].split(";")]
        s_ = pd.Series({k: float(v) for k, v in pairs}).sort_values()
        fig, ax = plt.subplots(figsize=(7, 3))
        ax.barh(s_.index, s_.values, color=["#c0392b" if v > 0 else "#2471a3" for v in s_.values])
        ax.axvline(0, color="k", lw=.6); ax.set_xlabel("SHAP value (+ pushes toward alert)"); ax.set_title("Top 4 SHAP contributions")
        fig.tight_layout(); st.pyplot(fig); plt.close(fig)
        st.write(f"**Plain language:** {r['plain_language']}")
        st.caption("SHAP describes the model, not causes.")

with tabs[9]:
    st.subheader("Figures from the notebook"); st.caption(TRAIN_NOTE)
    for fname, cap in [("fig_outliers.png", "02. Outliers: IQR / Z-score"), ("fig_univariate.png", "03.A Univariate analysis"),
                       ("fig_bivariate_correlation.png", "03.B Bivariate analysis and correlation"),
                       ("fig_confusion_roc_pr.png", "06. Confusion matrices, ROC and PR curves"),
                       ("fig_reliability.png", "06. Reliability: scores are not probabilities"),
                       ("fig_shap_global.png", "07. Global SHAP importance")]:
        f = ASSETS / fname
        if f.exists():
            st.markdown(f"#### {cap}"); st.image(str(f), width="stretch")


# ---------------------------------------------------------
# 6. Live detection on the uploaded file
# ---------------------------------------------------------
st.divider()
st.header("Live CloudTrail Detection")

if res is None:
    if text is None:
        st.info("Upload a CloudTrail JSON file, or press Use demo events.")
else:
    if unknown:
        st.warning("Categories not seen in training (ignored by the Random Forest's one-hot encoder): "
                   + "; ".join(f"{c}: {', '.join(v[:5])}{' ...' if len(v) > 5 else ''}" for c, v in unknown))
    n, k = len(res), int(res.suspicious.sum())
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Events", f"{n:,}"); c2.metric("Flagged suspicious", f"{k:,}")
    c3.metric("Flag rate", f"{k / n:.1%}"); c4.metric("Flagged by both detectors", f"{int((res.rf_alert & res.if_alert).sum()):,}")
    st.caption(f"Source: {source}")
    for note in notes:
        st.warning(note)

    st.subheader("Explain one event")
    order = res.sort_values(["suspicious", "rf_score"], ascending=False).index[:500]
    i = st.selectbox("Event (flagged events first)", order, format_func=lambda j:
                     f"#{j}  {res.at[j, 'eventName']}  {res.at[j, 'time']:%m-%d %H:%M:%S}  "
                     f"{'flagged' if res.at[j, 'suspicious'] else 'not flagged'}")
    row = res.loc[i]
    x1, x2 = st.columns(2)
    x1.metric("Random Forest score", f"{row.rf_score:.3f}", "alert" if row.rf_alert else "no alert", delta_color="off")
    x2.metric("Anomaly score", f"{row.anomaly_score:.3f}", "alert" if row.if_alert else "no alert", delta_color="off")
    contrib = explain(res.loc[[i]])
    top = contrib.head(6)[::-1]
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.barh([f"{k} = {row[k]}" for k in top.index], top.values,
            color=["#c0392b" if v > 0 else "#2471a3" for v in top.values])
    ax.axvline(0, color="k", lw=.6)
    ax.set_xlabel("SHAP value (positive pushes the Random Forest score up)")
    fig.tight_layout(); st.pyplot(fig); plt.close(fig)
    st.caption("SHAP explains the Random Forest only. It describes the model, not the cause of the event.")
    if row.if_alert:
        st.write(f"**Rule-based notes for the anomaly alert** (not the Isolation Forest's own reasoning): {row.why}")

    st.subheader("Timeline (events per minute)")
    tl = (res.assign(minute=res.time.dt.floor("min")).groupby(["minute", "suspicious"]).size()
          .unstack(fill_value=0).rename(columns={False: "normal", True: "suspicious"}))
    st.bar_chart(tl)

    st.subheader("Events")
    show_df = res.copy()
    if live:
        y_ = pd.Series(labels, index=res.index)
        show_df["truth"] = np.where(y_ == 1, "attack", "normal")
        show_df["outcome"] = np.select(
            [(y_ == 1) & res.suspicious, (y_ == 0) & res.suspicious, (y_ == 1) & ~res.suspicious],
            ["TP (caught)", "FP (false alarm)", "FN (missed)"], "TN")
    only = st.checkbox("Show suspicious only", value=k > 0)
    shown = show_df[show_df.suspicious] if only else show_df
    cols = ["time", "eventSource", "eventName", "identity_type", "ip_kind", "epm_ident_name",
            "rf_score", "anomaly_score", "rf_alert", "if_alert", "why"] + (["truth", "outcome"] if live else [])
    view = shown[cols].rename(columns={"identity_type": "identity", "epm_ident_name": "calls/min (same identity+API)",
                                       "rf_score": "known-pattern score", "anomaly_score": "anomaly score",
                                       "rf_alert": "known-pattern alert", "if_alert": "anomaly alert", "why": "rule-based notes"})
    st.dataframe(view.sort_values("time").head(5000), width="stretch", height=380)
    if len(shown) > 5000:
        st.caption(f"Showing the first 5,000 of {len(shown):,} rows.")

    st.subheader("Aggregate")
    a, b = st.columns(2)
    a.write("Flagged by event name"); a.bar_chart(res[res.suspicious].eventName.value_counts().head(25))
    b.write("Flagged by identity type"); b.bar_chart(res[res.suspicious].identity_type.value_counts())

    if live:
        st.subheader("Detection rate per API call (attacks only)")
        det = res.assign(y=labels, rf=res.rf_alert.astype(int), iff=res.if_alert.astype(int), either=res.suspicious.astype(int))
        byn = (det[det.y == 1].groupby("eventName").agg(attacks=("y", "size"), caught_by_RF=("rf", "mean"),
                                                         caught_by_IF=("iff", "mean"), caught_by_either=("either", "mean"))
               .round(3).sort_values("attacks", ascending=False).head(25).reset_index())
        st.dataframe(byn, width="stretch", hide_index=True)
        with st.expander("Missed attacks (not flagged by either detector)"):
            missed = det[(det.y == 1) & (det.either == 0)]
            st.write(f"{len(missed):,} attack events were not flagged.")
            st.dataframe(missed[["time", "eventName", "identity_type", "ip_kind", "epm_ident_name", "rf_score", "anomaly_score"]]
                         .sort_values("time").head(500), width="stretch", height=300)
        with st.expander("False alarms (benign events flagged)"):
            fa = det[(det.y == 0) & (det.either == 1)]
            st.write(f"{len(fa):,} benign events were flagged.")
            st.dataframe(fa[["time", "eventName", "identity_type", "ip_kind", "epm_ident_name", "rf_score", "anomaly_score", "why"]]
                         .sort_values("time").head(500), width="stretch", height=300)
