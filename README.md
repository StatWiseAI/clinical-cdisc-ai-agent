# Clinical / Biometrics / CDISC Personal AI Agent

A deployment-ready Streamlit application for a personal AI agent focused on:
- Biometrics and clinical development workflows
- CDISC / ADaM / SDTM / TLF questions
- Uploaded dataset inspection (`.xpt`, `.csv`, `.xlsx`, `.parquet`)
- Retrieval over your own SOPs, standards, SAP snippets, reviewer guides, and study docs
- Grounded answers with visible source context

## Why this stack
This project uses **Streamlit** because it is the fastest professional path to a usable internal AI tool that one person can deploy within 5 days:
- fast UI delivery
- Python-only stack
- easy file upload workflow
- easy Docker deployment
- simple to extend later

## What is included
- Deployment-ready app source code
- Dockerfile + docker-compose
- environment template
- clinical system prompt
- local document retrieval (no vector DB required)
- XPT/ADaM/SDTM file inspection helpers
- validation checklist
- complete deployment guide
- 5-day execution plan

## Main capabilities
1. Chat with a biometrics / CDISC-focused AI agent
2. Upload one or more datasets and inspect structure, key variables, and sample statistics
3. Add internal documents to `data/knowledge/` and reindex them for grounded answers
4. Use a local TF-IDF retrieval layer to reduce hallucinations and improve explainability
5. Run locally or deploy with Docker

## Fastest path
1. Copy `.env.example` to `.env`
2. Add your model API key
3. Put your CDISC / SOP / SAP / standards files into `data/knowledge/`
4. Build the local index
5. Start the app with Docker Compose

Full instructions: `docs/DEPLOYMENT_GUIDE.md`
