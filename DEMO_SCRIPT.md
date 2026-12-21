# Short demo (about 3 minutes)

1. `streamlit run app/streamlit_app.py`
2. Say the problem: flag suspicious CloudTrail events for a security analyst. Alerts are leads, not proof.
3. Press **Use demo events**. Show the flagged count, timeline and event table.
4. **Explain one event**: pick a flagged event, read the SHAP bars, and say that SHAP covers the Random Forest only.
5. Upload `labeled_cloudtrail_a.zip`. Show precision, recall and false-alarm rate, then recall on seen and unseen scenarios.
6. Close with the limits: one training attack type, weak Random Forest recall on new attacks, many Isolation Forest alerts, questionable labels.
