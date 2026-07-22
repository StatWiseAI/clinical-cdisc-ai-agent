# Architecture

## Default architecture

User Browser
-> Streamlit UI
-> Local retrieval layer (TF-IDF)
-> LLM API (OpenAI-compatible)
-> Answer returned to browser

Optional side inputs:
- uploaded datasets (`.xpt`, `.csv`, `.xlsx`, `.parquet`)
- internal documents (`.pdf`, `.docx`, `.md`, `.txt`)

## Why this architecture
It is intentionally simple so one person can deploy and operate it quickly.

## Components
- `app.py`: user interface
- `src/auth.py`: basic login gate
- `src/datasets.py`: clinical dataset inspection
- `src/knowledge.py`: local indexing and retrieval
- `src/llm.py`: model call orchestration
- `prompts/system_prompt.md`: domain behavior layer

## Non-goals for version 1
- full RBAC
- audit database
- validated statistical engine
- semantic vector DB
- workflow automation
