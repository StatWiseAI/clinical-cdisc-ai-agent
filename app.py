import os
import sys
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent / "src"))

from config import AppConfig
from auth import login_gate
from knowledge import load_or_build_index, retrieve_context, list_knowledge_files
from datasets import save_uploaded_file, inspect_uploaded_dataset, summarize_dataset_for_prompt
from llm import answer_question

load_dotenv()
config = AppConfig.from_env()

st.set_page_config(
    page_title="Clinical / CDISC Personal AI Agent",
    page_icon="🧬",
    layout="wide",
)

if not login_gate(config):
    st.stop()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "dataset_context" not in st.session_state:
    st.session_state.dataset_context = []
if "knowledge_index" not in st.session_state:
    st.session_state.knowledge_index = None

st.title("🧬 Clinical / Biometrics / CDISC Personal AI Agent")
st.caption("Grounded assistant for biometrics, clinical development, ADaM/SDTM datasets, and internal standards.")

with st.sidebar:
    st.header("Workspace")
    st.write(f"**Model:** {config.openai_model}")
    st.write(f"**Knowledge files:** {len(list_knowledge_files(config.knowledge_dir))}")
    if st.button("Build / Refresh knowledge index", use_container_width=True):
        with st.spinner("Building knowledge index..."):
            st.session_state.knowledge_index = load_or_build_index(config, force_rebuild=True)
        st.success("Knowledge index ready.")

    st.divider()
    st.subheader("Upload datasets")
    uploaded_files = st.file_uploader(
        "Upload XPT / CSV / XLSX / PARQUET",
        type=["xpt", "csv", "xlsx", "parquet"],
        accept_multiple_files=True,
    )
    if uploaded_files:
        for file in uploaded_files:
            saved_path = save_uploaded_file(file, config.upload_dir)
            inspection = inspect_uploaded_dataset(saved_path)
            st.session_state.dataset_context.append(inspection)
        st.success("Dataset(s) uploaded and inspected.")

    if st.session_state.dataset_context:
        st.divider()
        st.subheader("Loaded datasets")
        for ds in st.session_state.dataset_context:
            st.markdown(f"**{ds['file_name']}**")
            st.write(f"Rows: {ds['rows']:,} | Columns: {ds['columns_count']}")
            st.write(f"Candidate key vars: {', '.join(ds['candidate_key_vars'][:8]) if ds['candidate_key_vars'] else 'None detected'}")

col1, col2 = st.columns([1.1, 0.9], gap="large")

with col1:
    st.subheader("Chat")
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    user_prompt = st.chat_input("Ask about CDISC, biometrics, clinical datasets, SAP logic, TLFs, or uploaded files...")
    if user_prompt:
        st.session_state.messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        if st.session_state.knowledge_index is None:
            st.session_state.knowledge_index = load_or_build_index(config, force_rebuild=False)

        dataset_summary = summarize_dataset_for_prompt(st.session_state.dataset_context)
        retrieved = retrieve_context(user_prompt, st.session_state.knowledge_index, top_k=config.top_k)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                answer = answer_question(
                    config=config,
                    user_question=user_prompt,
                    chat_history=st.session_state.messages[-8:],
                    retrieved_chunks=retrieved,
                    dataset_summary=dataset_summary,
                )
            st.markdown(answer)
        st.session_state.messages.append({"role": "assistant", "content": answer})

with col2:
    st.subheader("Grounding panel")
    if st.session_state.knowledge_index is None:
        st.info("Build the index or ask a question to load the current knowledge base.")
    else:
        st.success("Knowledge index loaded.")
        files = list_knowledge_files(config.knowledge_dir)
        if files:
            st.write("Indexed files:")
            for f in files[:30]:
                st.write(f"- {f}")
        else:
            st.warning("No knowledge files found in data/knowledge/. Add PDFs, DOCX, MD, or TXT files.")

    if st.session_state.dataset_context:
        st.divider()
        st.subheader("Dataset inspection")
        for ds in st.session_state.dataset_context:
            with st.expander(ds["file_name"], expanded=False):
                st.write(f"Rows: {ds['rows']:,}")
                st.write(f"Columns: {ds['columns_count']}")
                st.write("Columns:")
                st.code(", ".join(ds["columns"][:120]))
                if ds.get("preview_markdown"):
                    st.markdown(ds["preview_markdown"])

st.divider()
st.caption(
    "Important: this tool is an accelerator for professional biometrics work. It does not replace validated statistical programming, medical review, or formal QC."
)

# StatWise AI brand footer (added during productization)
try:
    st.markdown("""
    <div style="margin-top:24px;padding:12px 16px;border-top:1px solid #E3E9EF;color:#6B7A88;font-size:.82rem;text-align:center;">
    © 2026 <b>StatWise AI</b> — Data &amp; Analytics Consulting · statwiseai.com ·
    AI answers are model-generated interpretations; verify against your SOPs and data.
    </div>
    """, unsafe_allow_html=True)
except Exception:
    pass
