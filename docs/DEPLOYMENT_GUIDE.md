# Complete Deployment Guide

This guide is optimized for one person deploying a professional internal tool within **5 days**.

## Recommended default
Use **Streamlit + Docker Compose**.

Why this default:
- simplest deployable architecture
- Python only
- fast iteration with uploaded datasets
- easy to move later behind a reverse proxy or into Kubernetes

---

## 1. What this app already does
- secure app entry with basic login
- document retrieval from your own clinical / CDISC files
- uploaded dataset inspection for XPT / CSV / XLSX / Parquet
- AI answering grounded in dataset and file context
- Dockerized deployment

## 2. What you still need before deployment
- a model API key
- your knowledge documents in `data/knowledge/`
- one deployment target:
  - local VM
  - internal Linux server
  - cloud VM (AWS EC2, Azure VM, GCP VM, Hetzner, OVH, etc.)
- Docker and Docker Compose installed on that machine

## 3. Fast deployment path
### Step A — copy environment file
```bash
cp .env.example .env
```

### Step B — edit `.env`
At minimum, change:
- `APP_USERNAME`
- `APP_PASSWORD`
- `OPENAI_API_KEY`
- optionally `OPENAI_MODEL`

### Step C — add knowledge files
Put your internal documents here:
- CDISC conventions
- SOPs
- standards catalogs
- shell tables
- reviewer guides
- SAP excerpts
- programming conventions

Folder:
```bash
data/knowledge/
```

Supported file types:
- PDF
- DOCX
- MD
- TXT

### Step D — start with Docker
```bash
docker compose up --build -d
```

### Step E — open the app
Browser:
```text
http://localhost:8501
```

If deployed on a server:
```text
http://YOUR_SERVER_IP:8501
```

### Step F — build the knowledge index
Inside the app sidebar, click:
**Build / Refresh knowledge index**

---

## 4. Local development mode
If you want to run without Docker:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
streamlit run app.py
```

---

## 5. Recommended production setup in 5 days
For a realistic 5-day solo deployment, do this:

### Day 1
- configure `.env`
- add knowledge files
- run locally
- test with one ADaM XPT file and a few SOPs

### Day 2
- refine the system prompt
- validate answer style
- test SDTM and ADaM questions
- test dataset upload limits

### Day 3
- deploy to a Linux VM with Docker Compose
- secure the VM firewall
- expose only the required port
- decide whether to put Nginx in front later

### Day 4
- create a small validation pack
- test top 20 real questions
- test two or three real datasets
- document known limitations

### Day 5
- set a strong password
- take a backup of `.env` and `data/knowledge/`
- onboard users
- go live with a limited pilot

---

## 6. Recommended server sizing
For a small internal pilot:
- 2 vCPU
- 4 to 8 GB RAM
- 30+ GB disk

If you index many large PDFs or upload many large datasets, use more RAM.

---

## 7. Security hardening checklist
Minimum:
- change default username and password
- restrict server access by VPN or IP allowlist if possible
- do not expose `.env`
- do not store production secrets in Git
- use HTTPS if exposed beyond a private network
- keep the tool for internal decision support, not validated production statistics

---

## 8. Reverse proxy option (recommended after the first live pilot)
After the first successful deployment, add Nginx or Traefik in front of Streamlit for:
- HTTPS termination
- basic IP restriction
- cleaner domain routing
- future SSO integration

This package does not force that step so you can deploy faster.

---

## 9. Known limitations
- retrieval is local TF-IDF, not a semantic vector database
- basic login is not enterprise SSO
- dataset understanding is metadata- and preview-based, not full statistical validation
- not suitable as a validated GxP production system without additional controls

---

## 10. Upgrade path after initial deployment
When the first version is useful, then upgrade to:
- SSO / OAuth
- PostgreSQL-backed session and audit storage
- semantic vector DB
- FastAPI backend
- role-based admin panel
- human approval workflows

