 # OpsGuard Triage — Gemini Workflow Criticality & Risk Scoring

OpsGuard Triage is a dataset-driven triage tool with a Streamlit web interface.
It reads CSV or JSON records, cleans them, assigns a criticality level (using a
supplied value, a locally trained scikit-learn text model, or transparent
keyword rules), asks Gemini through LangChain for a structured analysis,
computes a deterministic rule-based risk score, and exports JSON, CSV and
Markdown reports.

The project calls a pretrained Gemini model for inference; it does **not** train
or fine-tune Gemini. The criticality model is a local TF-IDF + logistic
regression pipeline trained from [the labeled examples](data/criticality_training.csv).
Numeric risk scoring stays a visible, deterministic rule. The replay mode feeds
sample rows one at a time; it is not a production message broker or monitoring
service.

