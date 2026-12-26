# StatWise AI — Clinical / Biometrics / CDISC Agent

A professional Streamlit workbench for biometrics and clinical-data teams: explore
ADaM-style datasets with **automated statistical analyses**, get **grounded AI answers**
over your own SOPs, and onboard your own data in minutes.

Part of the **StatWise AI** analytics portfolio — statwiseai.com.

## What's inside

| Tab | Content |
|---|---|
| **Overview** | Study snapshot: arms, N, sex/age distributions, baseline comparability |
| **Datasets** | Per-dataset inspection: rows/cols, detected CDISC pattern, missing-value audit, preview |
| **Statistical Analysis** | Auto-routed analyses: demographics & disposition (ADSL), efficacy profiles with Welch t-tests on change-from-baseline (BDS), Kaplan–Meier curves + multivariate log-rank (TTE), AE incidence & SOC tables (ADAE), generic profiling otherwise |
| **AI Agent** | Chat grounded in (1) the loaded datasets, (2) the **computed analysis results** (labelled authoritative), (3) your own SOP/SAP documents via local TF-IDF retrieval with source citations |
| **Knowledge Base** | Manage and index SOPs, SAPs, reviewer guides (PDF/MD/TXT/DOCX) |
| **Data Structure & Templates** | The exact variables each dataset type needs, with downloadable templates |

## Example study (bundled, simulated)

**STAT-2024-01** — a deterministic, fully simulated 24-week Phase II hypertension trial
(180 subjects, 3 arms, 6 sites): ADSL (subject level), ADVS (≈ 4,300 vital-sign rows),
ADTTE (overall survival), ADAE (≈ 350 adverse events). Realistic effect sizes, dropouts,
censoring and event rates. **No real patient data.**

## Run your own data

Sidebar → *Upload my own datasets* → CSV / XLSX / XPT / Parquet. The agent detects the
dataset pattern from its variables (see the Data Structure tab) and runs the matching
analyses; AI answers stay grounded in your files and computed results.

## Authentication

Basic gate for internal deployment: set `APP_USERNAME` / `APP_PASSWORD`
(environment variables or `.streamlit/secrets.toml` — defaults `admin` / `change_me_now`).
Replace with the AnalyticsHub portal's authentication when the platform is live.

## Run locally

```bash
pip install -r requirements.txt
streamlit run app.py
```
Windows: `run_windows.bat`. Containers: `Dockerfile` + `docker-compose.yml`.

## Optional AI

Set `OPENAI_API_KEY` (optionally `OPENAI_MODEL`, `OPENAI_BASE_URL`). Without a key the
analyses run fully but the agent explains it cannot chat.

## Test

```bash
python -m unittest discover -s tests -v   # utility tests
# full-app check (all tabs execute): see scripts/ or use streamlit.testing.v1.AppTest
```

---
Simulated data; AI outputs are interpretations, not validated clinical programming
and never a substitute for statistical QC of regulatory deliverables.
