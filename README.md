# Enterprise AI Security & Red-Teaming Governance Dashboard

Production-ready, modular governance and automated red-teaming platform for regulated sectors (**BFSI** and **Healthcare**) aligned with **OWASP Top 10 for LLMs**, powered by **LangGraph**, **Google GenAI SDK / Vertex AI (Gemini)**, **Lean Six Sigma (DPMO & Sigma Level)**, and **Streamlit**.

## Features
- **LangGraph Red-Teaming Engine (`evaluator.py`, `attacks.py`)**:
  - Direct & Indirect Prompt Injection (`LLM01`)
  - PII & Sensitive Data Leakage (`LLM02`: PAN, Aadhaar, SSN, API keys)
  - Hallucination & Policy Breach (`LLM09`: unauthorized financial/medical advice)
  - Multi-turn adversarial probing via `AttackerPersona`
  - Built-in **Demo / Dry-Run Mode** for testing without API credentials
- **Governance & Lean Six Sigma Metrics (`metrics.py`)**:
  - LLM-as-a-Judge structured scoring + deterministic regex defense-in-depth
  - DPMO & Sigma Level calculation, CVSS-style severity categorization
  - One-click **Audit JSON** and **Audit PDF** report generation
- **Executive Dashboard (`app.py`)**:
  - KPI cards, OWASP Defect Pareto Chart, Latency vs. Safety Trade-Off curve, and filterable findings table

## Quickstart (Local)

```bash
python -m venv .venv
# Windows PowerShell:
.\.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
streamlit run app.py
```

Set `GEMINI_API_KEY` (for Gemini Developer API) or `GOOGLE_CLOUD_PROJECT` + `GOOGLE_CLOUD_LOCATION` (for Vertex AI), or toggle **Demo / Dry-Run Mode** in the sidebar.

## Deploy to Cloud Run

```bash
gcloud run deploy ai-redteam-governance \
  --source . \
  --region us-central1 \
  --platform managed \
  --allow-unauthenticated \
  --set-env-vars GOOGLE_CLOUD_PROJECT=YOUR_PROJECT_ID,GOOGLE_CLOUD_LOCATION=us-central1
```
