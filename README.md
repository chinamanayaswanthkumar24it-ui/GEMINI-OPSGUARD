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

## Project layout

```text
app.py                 Streamlit interface
automation.py          Command-line entry point
gemini_utils.py        Shared Gemini client configuration
modules/               Intake, classification, Gemini engine, risk, reports
data/                  Demo datasets and classifier training data
tests/                 Unit tests
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
cp .env.example .env             # Windows: Copy-Item .env.example .env
```

Add a restricted Gemini API key to `.env`:

```text
GEMINI_API_KEY=your_key_here
```

## Run the web interface

```bash
streamlit run app.py
```

Pick a bundled demo dataset or upload a UTF-8 CSV/JSON file (max 500 records,
5 MB). Enable "Replay records one at a time" to process rows sequentially with
a configurable pause. Triage requires a valid Gemini API key in `.env`.

Finished runs offer JSON, CSV and Markdown downloads and are also saved under
`reports/` (ignored by Git). Records must be flat objects; CSV files need a
unique header row. JSON may be an array, a single object, or an object with a
`records` array.

## Run from the command line

```bash
python automation.py --input data/ecommerce.csv
python automation.py --input data/monitoring.json --replay --interval 1
```

Without `--input`, `automation.py` runs the three built-in sample prompts and
writes `results.txt`. Two minimal smoke tests are also included:

```bash
python simple_tut.py      # LangChain + Gemini
python simple_prompt.py   # Google GenAI SDK
```

## Pipeline and safety

1. Read and validate a CSV/JSON dataset.
2. Normalize flat fields and set criticality (supplied value, ML model, or keyword rules).
3. Ask Gemini for a summary, pros, cons, risks, mitigations and a recommendation.
4. Score risk locally from criticality, amount and sensitive-topic indicators.
5. Flag high-risk records for human review and export everything.

Gemini output is advisory and treated as untrusted text. No external actions
are executed. Do not upload personal, confidential or real medical data; use
synthetic or de-identified records. This is not a clinical decision-support
tool.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Reports and screenshots

`OpsGuard_Triage_Report.docx` / `.pdf` summarize the three sample prompts, and
`screenshots/` holds formatted renders of `results.txt`.
