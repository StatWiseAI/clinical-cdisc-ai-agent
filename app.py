# ============================================================
# StatWise AI — Clinical / Biometrics / CDISC Agent
# Example study: STAT-2024-01 (simulated Phase II antihypertensive)
# Tabs: Overview · Datasets · Statistical Analysis · AI Agent ·
#       Knowledge Base · Data Structure & Templates
# ============================================================
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from dotenv import load_dotenv

sys.path.append(str(Path(__file__).parent / "src"))

from analysis import (AnalysisError, adsl_panel, ae_panel, analysis_summary_text, bds_panel, detect_type, generic_panel, tte_panel, adsl_advanced, bds_advanced, tte_advanced, ae_advanced)
from auth import login_gate
from config import AppConfig
from datasets import (inspect_uploaded_dataset, load_table_any, save_uploaded_file,
                      summarize_dataset_for_prompt)
from knowledge import list_knowledge_files, load_or_build_index, retrieve_context
from llm import answer_question
import synthetic_data

load_dotenv()
config = AppConfig.from_env()

NAVY, ORANGE, MUTED, GRID = "#1E4C6E", "#E46726", "#6B7A88", "#E3E9EF"
PALETTE = ["#1E4C6E", "#E46726", "#3E8E7E", "#7C5CBF"]

st.set_page_config(page_title="StatWise AI — Clinical & CDISC Agent", page_icon="🧬", layout="wide")

if not login_gate(config):
    st.stop()

EXAMPLE_DIR = Path(__file__).parent / "data" / "example"
EXAMPLE_NAMES = {"adsl.csv": "ADSL — Subject-Level Analysis Dataset",
                 "advs.csv": "ADVS — Vital Signs (BDS)",
                 "adtte.csv": "ADTTE — Overall Survival (TTE)",
                 "adae.csv": "ADAE — Adverse Events"}


def ensure_examples():
    EXAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    if not (EXAMPLE_DIR / "adsl.csv").exists():
        with st.spinner("Generating example study (one-time, deterministic)…"):
            synthetic_data.generate_all(EXAMPLE_DIR)
import synthetic_onc


ONC_DIR = Path(__file__).parent / "data" / "example_onc"
ONC_NAMES = {"adsl.csv": "ADSL — Subject-Level Analysis Dataset",
             "adtte.csv": "ADTTE — Progression-Free Survival (TTE)",
             "adae.csv": "ADAE — Adverse Events"}


def ensure_onc_examples():
    ONC_DIR.mkdir(parents=True, exist_ok=True)
    if not (ONC_DIR / "adsl.csv").exists():
        with st.spinner("Generating oncology example study (one-time, deterministic)…"):
            synthetic_onc.generate_all(ONC_DIR)


ensure_examples()

if "messages" not in st.session_state:
    st.session_state.messages = []
if "dataset_context" not in st.session_state:
    st.session_state.dataset_context = []
if "knowledge_index" not in st.session_state:
    st.session_state.knowledge_index = None


def style_fig(fig, height=340, legend=True):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(color="#22303C", size=12), colorway=PALETTE,
                      showlegend=legend,
                      legend=dict(orientation="h", y=1.1, x=0) if legend else {},
                      xaxis=dict(gridcolor=GRID, zeroline=False),
                      yaxis=dict(gridcolor=GRID, zeroline=False))
    return fig


# ---------------- data source ----------------
with st.sidebar:
    st.markdown(f"""
    <div style="background:{NAVY};border-radius:12px;padding:14px 18px;margin-bottom:14px;">
      <div style="color:#fff;font-size:1.2rem;font-weight:800;">Stat<span style="color:{ORANGE}">Wise</span> AI</div>
      <div style="color:#cfe0ee;font-size:.85rem;">Clinical · Biometrics · CDISC Agent</div>
    </div>""", unsafe_allow_html=True)

    source = st.radio("Data source", ["Example study — STAT-2024-01 (hypertension)",
                                      "Example study — ONC-2025-02 (oncology, PFS survival)",
                                      "Upload my own datasets"],
                      help="Two fully simulated example studies: a Phase II hypertension trial "
                           "(4 ADaM datasets) and a Phase II oncology trial with progression-free "
                           "survival endpoints (ADSL + ADTTE + ADAE). Your uploads stay in this session.")
    st.divider()
    st.subheader("Study context (optional)")
    phase = st.selectbox("Trial phase", ["auto / not specified", "Preclinical", "Phase I", "Phase II",
                                         "Phase III", "Phase IV", "Medical device study", "Observational"])
    indica = st.text_input("Indication / disease", placeholder="e.g. hypertension, oncology, rare disease…",
                           help="Descriptive only: shapes AI wording. The statistics adapt to your DATA, never to this setting.")
    st.session_state["study_phase"] = phase
    st.session_state["study_indication"] = indica.strip()
    st.divider()
    st.subheader("Knowledge base")
    st.caption(f"{len(list_knowledge_files(config.knowledge_dir))} document(s) indexed for grounded answers")
    if st.button("Build / Refresh knowledge index", use_container_width=True):
        with st.spinner("Building knowledge index…"):
            st.session_state.knowledge_index = load_or_build_index(config, force_rebuild=True)
        st.success("Knowledge index ready.")
    st.divider()
    st.caption("Simulated data only — no real patient information. "
               "AI outputs are interpretations, not validated clinical programming.")

datasets: dict[str, dict] = {}

if source.startswith("Example study"):
    onc = "ONC" in source
    if onc:
        ensure_onc_examples()
    ex_dir, ex_names = (ONC_DIR, ONC_NAMES) if onc else (EXAMPLE_DIR, EXAMPLE_NAMES)
    for fname, label in ex_names.items():
        df = pd.read_csv(ex_dir / fname)
        datasets[label] = {"df": df, "kind": detect_type(df), "name": fname, "src": "example"}
else:
    ups = st.file_uploader("Upload XPT / CSV / XLSX / PARQUET", type=["xpt", "csv", "xlsx", "parquet"],
                           accept_multiple_files=True)
    if ups:
        for f in ups:
            try:
                df = load_table_any(save_uploaded_file(f, config.upload_dir))
                datasets[f.name] = {"df": df, "kind": detect_type(df), "name": f.name, "src": "upload"}
            except Exception as e:
                st.sidebar.error(f"{f.name}: could not read ({type(e).__name__}).")
    else:
        st.info("⬅ Upload datasets, or switch to the example study in the sidebar.")

# ---------------- header ----------------
st.title("🧬 Clinical / Biometrics / CDISC Agent")
_ind = st.session_state.get("study_indication") or ""
_ph = st.session_state.get("study_phase") or ""
_has_ctx = bool(_ind) or (_ph and _ph != "auto / not specified")
st.caption(("Study context: " + _ind + (" — " + _ph if _ph and _ph != "auto / not specified" else "") + " — " if _has_ctx else "")
           + "Explore ADaM-style datasets with automated statistical analyses, then interrogate "
             "them — and your own SOPs — with a grounded AI agent. Works for any indication, phase "
             "or device study: the analyses adapt to your data, not to a fixed indication.")

tab_over, tab_data, tab_stats, tab_ai, tab_know, tab_struct = st.tabs(
    ["🏥 Overview", "📁 Datasets", "📊 Statistical Analysis",
     "🤖 AI Agent", "📚 Knowledge Base", "📖 Data Structure & Templates"])

# ================= Overview =================
with tab_over:
    if not datasets:
        st.info("No datasets active — switch the sidebar data source to the example study or upload files.")
    else:
        cols = st.columns(min(4, len(datasets)))
        for col, (label, d) in zip(cols, list(datasets.items())[:4]):
            df = d["df"]
            with col:
                st.markdown(f"""
                <div class="sw-kpi"><div class="t">{d['kind']}</div>
                <div class="v">{len(df):,}</div>
                <div style="font-size:.78rem;color:{MUTED}">rows · {df.shape[1]} cols</div></div>""",
                unsafe_allow_html=True)
        if "ONC" in source:
            st.markdown("#### Active study: **ONC-2025-02** (simulated) — a Phase II randomised trial of "
                        "ONC-220 + SoC vs SoC alone in advanced solid tumours, 2 arms, 8 sites, "
                        "primary endpoint progression-free survival (ADTTE).")
        else:
            st.markdown("#### Active study: **STAT-2024-01** (simulated) — a 24-week Phase II trial of "
                        "STAT-100 in hypertension, three arms, 6 sites.")
        adsl = next((d["df"] for d in datasets.values() if d["kind"] == "ADSL"), None)
        if adsl is not None:
            c1, c2 = st.columns(2)
            with c1:
                fig = px.histogram(adsl, x="ARM", color="SEX", barmode="group",
                                   color_discrete_sequence=[NAVY, ORANGE])
                fig.update_layout(xaxis_title=None)
                st.plotly_chart(style_fig(fig, 330), use_container_width=True)
                st.caption("Randomised subjects by arm and sex.")
            with c2:
                fig2 = px.histogram(adsl, x="AGE", color="ARM", nbins=20, barmode="overlay",
                                    color_discrete_sequence=PALETTE, opacity=0.65)
                st.plotly_chart(style_fig(fig2, 330), use_container_width=True)
                st.caption("Age distribution by arm — baseline comparability at a glance.")
        st.markdown("""<div class="sw-note">Everything in this app works the same on <b>your</b> data:
        upload datasets with the documented CDISC-style variables and the analyses and the AI agent
        adapt automatically.</div>""", unsafe_allow_html=True)

# ================= Datasets =================
with tab_data:
    if not datasets:
        st.info("No datasets active.")
    else:
        for label, d in datasets.items():
            df = d["df"]
            with st.expander(f"**{label}** — {len(df):,} rows × {df.shape[1]} cols · detected type: **{d['kind']}**"):
                c1, c2 = st.columns([2, 1])
                with c1:
                    st.dataframe(df.head(8), use_container_width=True)
                with c2:
                    miss = df.isna().mean().round(3) * 100
                    mm = miss[miss > 0]
                    st.metric("Missing cells", f"{df.isna().sum().sum():,}")
                    st.metric("Duplicate rows", f"{df.duplicated().sum():,}")
                    if len(mm):
                        st.caption("Columns with missing: " + ", ".join(f"{c} ({v:.0f}%)" for c, v in mm.head(6).items()))
                st.caption("Preview of first 8 rows.")

# ================= Statistical Analysis =================
with tab_stats:
    if not datasets:
        st.info("No datasets active.")
    else:
        chosen = st.selectbox("Dataset to analyse", list(datasets.keys()))
        d = datasets[chosen]
        df, kind = d["df"], d["kind"]
        st.markdown(f"Detected structure: **{kind}**" +
                    (" — CDISC-style analyses follow." if kind != "GENERIC" else
                     " — generic profiling (no CDISC pattern matched)."))
        depth = st.radio("Analysis depth", ["Basic", "Advanced"], horizontal=True,
                         help="Basic: descriptives + primary comparisons. Advanced: pairwise "
                              "tests with multiplicity control, effect sizes, nonparametric "
                              "alternatives, Cox regression, exact tests — the full biometry kit.")
        panel = None
        try:
            if kind == "ADSL":
                panel = adsl_panel(df)
                c1, c2 = st.columns(2)
                with c1:
                    fig = px.bar(panel["by_arm"], x="ARM", y="Subjects", color_discrete_sequence=[NAVY])
                    st.plotly_chart(style_fig(fig, 320, legend=False), use_container_width=True)
                with c2:
                    comp = panel.get("completion_pct")
                    if comp is None or comp.dropna().empty:
                        st.info("No disposition status (EOSSTT) in this dataset — completion rate n/a.")
                    else:
                        cc = comp.reset_index()
                        cc.columns = ["ARM", "pct"]
                        fig2 = px.bar(cc, x="ARM", y="pct", labels={"pct": "% completed"},
                                      color_discrete_sequence=[ORANGE])
                        st.plotly_chart(style_fig(fig2, 320, legend=False), use_container_width=True)
                st.markdown("**Age by arm** — ANOVA across arms: " +
                            (f"p = {panel['age_anova_p']:.3f} (baseline comparability)"
                             if panel.get("age_anova_p") else "n/a"))
                st.dataframe(panel["age"], use_container_width=True)
            elif kind == "BDS":
                panel = bds_panel(df)
                paramcd = st.selectbox("Parameter", panel["params"]["PARAMCD"],
                                       format_func=lambda pc: panel["params"].set_index("PARAMCD").loc[pc, "PARAM"])
                if paramcd != panel["paramcd"]:
                    sub = df[df["PARAMCD"] == paramcd]
                    panel = bds_panel(pd.concat([sub, df.drop(df.index)])) if False else bds_panel(
                        pd.concat([df.drop(df.index[df["PARAMCD"] != paramcd])]))
                agg = panel["profile"]
                fig = px.line(agg, x="AVISITN", y="mean", color="ARM", markers=True,
                              labels={"AVISITN": "Study week", "mean": "Mean value"})
                for arm, g in agg.groupby("ARM"):
                    fig.add_scatter(x=g["AVISITN"], y=g["mean"] + 2 * g["se"], line=dict(width=0), showlegend=False)
                    fig.add_scatter(x=g["AVISITN"], y=g["mean"] - 2 * g["se"], fill="tonexty",
                                    line=dict(width=0), showlegend=False, fillcolor="rgba(30,76,110,0.10)")
                st.plotly_chart(style_fig(fig, 380), use_container_width=True)
                st.caption("Mean ± 2×SE by visit — the classic efficacy profile plot.")
                if panel["tests"]:
                    tt = pd.DataFrame(panel["tests"])
                    st.markdown(f"**Change from baseline at {panel['last_visit']} — Welch t-test vs placebo**")
                    st.dataframe(tt.round(4), use_container_width=True, hide_index=True)
                    st.caption("Computed on completers at the last visit (observed cases). "
                               "A pre-specified mixed model would handle missing visits differently — "
                               "treat these p-values as descriptive, not confirmatory.")
            elif kind == "TTE":
                panel = tte_panel(df)
                fig = go.Figure()
                for i, (arm, (ts, ss)) in enumerate(panel["curves"].items()):
                    fig.add_scatter(x=ts, y=ss * 100, name=arm, mode="lines",
                                    line=dict(color=PALETTE[i % len(PALETTE)], width=3))
                fig.update_layout(yaxis_title="Event-free (%)", xaxis_title="Months")
                st.plotly_chart(style_fig(fig, 400), use_container_width=True)
                st.caption(f"Kaplan–Meier event-free curves. Multivariate log-rank p = **{panel['logrank_p']:.4f}**. "
                           "Censoring handled by the KM estimator; small-subject arms give wide curves.")
            elif kind == "AE":
                panel = ae_panel(df)
                inc = panel["incidence"].reset_index()
                inc.columns = ["ARM", "Subjects with ≥1 AE"]
                c1, c2 = st.columns(2)
                with c1:
                    fig = px.bar(inc, x="ARM", y="Subjects with ≥1 AE", color_discrete_sequence=[ORANGE])
                    st.plotly_chart(style_fig(fig, 330, legend=False), use_container_width=True)
                with c2:
                    soc = panel["soc"].reset_index().melt(id_vars="AESOC", var_name="ARM", value_name="n")
                    fig2 = px.bar(soc, x="AESOC", y="n", color="ARM", barmode="group")
                    fig2.update_layout(xaxis_title=None, xaxis_tickangle=-30)
                    st.plotly_chart(style_fig(fig2, 330), use_container_width=True)
                st.dataframe(panel["top_pt"], use_container_width=True, hide_index=True)
                st.caption("Top preferred terms by subject count. Serious AEs: " +
                           (f"{len(panel['serious'])} — review these individually." if len(panel["serious"]) else "none."))
            else:
                panel = generic_panel(df)
                st.dataframe(panel["numeric"], use_container_width=True)
                for c, vc in panel["categorical"].items():
                    st.markdown(f"**{c}**: " + ", ".join(f"{k} ({v})" for k, v in vc.items()))
            if panel is not None and depth == "Advanced":
                st.divider()
                st.markdown("##### Advanced analyses")
                try:
                    if kind == "ADSL":
                        adv = adsl_advanced(df)
                        if "table1" in adv:
                            st.markdown("**Table 1 — baseline characteristics by arm**")
                            st.dataframe(adv["table1"], use_container_width=True, hide_index=True)
                        if "tukey" in adv and len(adv["tukey"]):
                            c1, c2 = st.columns(2)
                            with c1:
                                st.markdown("**Age — Tukey pairwise comparisons** (family-wise controlled)")
                                st.dataframe(adv["tukey"], use_container_width=True, hide_index=True)
                            with c2:
                                st.markdown(f"Effect size η² = **{adv['eta_squared']}** · "
                                            f"Kruskal–Wallis p = **{adv['kruskal_p']}** (nonparametric check) · "
                                            f"Disposition × arm chi² p = **{adv.get('disposition_chi2_p')}**")
                    elif kind == "BDS":
                        adv = bds_advanced(df, panel["paramcd"])
                        if adv.get("mw_tests"):
                            st.markdown(f"**Change from baseline at visit {adv['visit']} — Mann–Whitney U with Holm correction**")
                            st.dataframe(pd.DataFrame(adv["mw_tests"]), use_container_width=True, hide_index=True)
                        else:
                            st.caption("Advanced BDS tests need CHG and multiple arms.")
                    elif kind == "TTE":
                        adv = tte_advanced(df)
                        st.caption(adv.get("cox_note", ""))
                        if "cox" in adv:
                            st.markdown("**Cox regression — hazard ratios (HR < 1 = lower risk)**")
                            st.dataframe(adv["cox"], use_container_width=True)
                        for m in (12, 24):
                            if f"landmark_{m}" in adv:
                                st.dataframe(adv[f"landmark_{m}"], use_container_width=True, hide_index=True)
                    elif kind == "AE":
                        adv = ae_advanced(df)
                        if adv.get("fisher"):
                            st.markdown(f"**AE incidence — Fisher exact vs {adv['ref']}**")
                            st.dataframe(pd.DataFrame(adv["fisher"]), use_container_width=True, hide_index=True)
                except Exception as e:
                    st.caption(f"Advanced block incomplete: {type(e).__name__}.")
            if panel is not None:
                st.session_state[f"summary_{d['name']}"] = analysis_summary_text(kind, panel)
        except AnalysisError as e:
            st.error(str(e))
        except Exception as e:
            st.error(f"Analysis could not complete on this dataset: {type(e).__name__} — check the Data Structure tab for the expected layout.")

# ================= AI Agent =================
with tab_ai:
    ds_ctx = []
    for label, d in datasets.items():
        dfx = d["df"]
        num = dfx.select_dtypes("number").describe().T[["mean", "std", "min", "max"]].round(2)
        ctx = (f"Dataset: {label} (type {d['kind']}); {len(dfx):,} rows x {dfx.shape[1]} columns. "
               f"Columns: {', '.join(map(str, dfx.columns))}.")
        if len(num):
            ctx += " Numeric summary — " + "; ".join(
                f"{i}: mean {r['mean']}, sd {r['std']}, range {r['min']}–{r['max']}" for i, r in num.head(12).iterrows())
        extra = st.session_state.get(f"summary_{d['name']}")
        if extra:
            ctx += f"\nCOMPUTED ANALYSIS RESULTS (authoritative, calculated in-app): {extra}"
        ds_ctx.append(ctx)
    _ph = st.session_state.get("study_phase") or ""
    _ind = st.session_state.get("study_indication") or ""
    study_note = ""
    if _ind or (_ph and _ph != "auto / not specified"):
        study_note = f"\nSTUDY CONTEXT (user-provided, descriptive): phase={_ph or 'unspecified'}; indication={_ind or 'unspecified'}."
    knowledge_index = st.session_state.knowledge_index
    if knowledge_index is None:
        knowledge_index = load_or_build_index(config)

    for m in st.session_state.messages:
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
    if prompt := st.chat_input("Ask about the datasets, the computed results, CDISC standards, or your SOPs…"):
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            chunks = retrieve_context(prompt, knowledge_index, config.top_k) if knowledge_index else []
            with st.spinner("Thinking…"):
                answer = answer_question(config, prompt, st.session_state.messages[-8:], chunks,
                                         (("\n\n".join(ds_ctx) if ds_ctx else "No datasets loaded.") + study_note))
            st.markdown(answer)
            if chunks:
                with st.expander("Sources"):
                    for ch in chunks:
                        st.caption(f"• {ch['source']} (chunk {ch['chunk_id']})")
        st.session_state.messages.append({"role": "assistant", "content": answer})
    if not config.openai_api_key:
        st.warning("No OPENAI_API_KEY configured — the agent can't answer yet. Add it to the environment/secrets, then reload.", icon="⚠️")

# ================= Knowledge Base =================
with tab_know:
    c1, c2 = st.columns([1, 2])
    with c1:
        files = list_knowledge_files(config.knowledge_dir)
        st.metric("Documents", len(files))
        for f in files:
            st.caption(f"• {f}")
        st.caption("Add PDFs/MD/TXT/DOCX (SOPs, SAPs, reviewer guides) to data/knowledge/, then rebuild the index in the sidebar.")
    with c1:
        st.markdown("**Admin: upload SOPs / SAPs / standards**")
        ups = st.file_uploader("Add documents (PDF, DOCX, TXT, MD)", type=["pdf", "docx", "txt", "md"],
                               accept_multiple_files=True, key="kb_upload")
        if ups and st.button("Save to knowledge base & rebuild index", type="primary", use_container_width=True):
            n_ok = 0
            for f in ups:
                dest = Path(config.knowledge_dir) / f.name
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(f.getbuffer())
                n_ok += 1
            with st.spinner("Rebuilding index…"):
                st.session_state.knowledge_index = load_or_build_index(config, force_rebuild=True)
            st.success(f"{n_ok} document(s) added and indexed — they now ground every answer.")
        st.caption("Naming convention: an ID prefix makes citations clean, e.g. "
                   "`SOP-BIOM-001_v2.0_SAP-preparation.pdf` — file names are cited as sources in AI answers.")
    with c2:
        st.markdown("""<div class="sw-note"><b>Starter pack (replace me):</b> this deployment ships with four
        <b>placeholder SOPs</b> (SAP preparation, ADaM standards, independent QC, data handling &amp; privacy)
        plus reference standards (ICH E9, device statistical considerations, a FDA statistical review,
        Define-XML). They are real documents to demonstrate grounding — <b>replace the placeholders with
        your own controlled SOPs</b> using the upload panel on the left.</div>""",
        unsafe_allow_html=True)
        st.markdown("""<div class="sw-note"><b>How grounding works:</b> your documents are chunked and
        TF-IDF-indexed locally. For each question the agent retrieves the top passages and must cite them;
        if the knowledge base lacks the answer it says so instead of inventing. No document ever leaves this
        deployment — only the retrieved passages and your question go to the LLM.</div>""",
        unsafe_allow_html=True)

# ================= Data Structure & Templates =================
with tab_struct:
    st.subheader("Expected data structure (CDISC ADaM-style)")
    st.markdown("""<div class="sw-note">The agent auto-detects four dataset patterns. You don't need the
    full CDISC specification — matching the key variables below is enough. Extra columns are ignored.</div>""",
    unsafe_allow_html=True)
    specs = {
        "ADSL — Subject-Level (one row per subject)": pd.DataFrame({
            "Variable": ["STUDYID", "USUBJID", "SITEID", "AGE", "SEX", "RACE", "ARM / TRT01A",
                         "SAFFL / ITTFL", "EOSSTT", "DISCREAS", "WEIGHT / HEIGHT / BMI"],
            "Type": ["text"] * 7 + ["Y/N", "text", "text", "number"],
            "Description": ["Study identifier", "Unique subject identifier (required)",
                            "Investigator site", "Age in years", "M / F", "Race category",
                            "Planned/actual treatment arm (required)",
                            "Safety / ITT population flags", "COMPLETED / DISCONTINUED",
                            "Reason for discontinuation", "Baseline anthropometrics"]}),
        "ADVS / BDS — Continuous measurements (many rows per subject)": pd.DataFrame({
            "Variable": ["USUBJID", "PARAMCD / PARAM", "AVAL", "ABASE", "CHG", "AVISITN / AVISIT", "AVALU"],
            "Type": ["text", "code / text", "number", "number", "number", "number / text", "text"],
            "Description": ["Subject identifier (required)", "Parameter code & name (e.g. SYSBP)",
                            "Analysis value (required)", "Baseline value", "Change from baseline",
                            "Analysis visit number & label (required)", "Unit"]}),
        "ADTTE — Time-to-Event (one row per subject)": pd.DataFrame({
            "Variable": ["USUBJID", "PARAMCD / PARAM", "AVAL", "CNSR", "EVNTDESC"],
            "Type": ["text", "code / text", "number", "0/1", "text"],
            "Description": ["Subject identifier (required)", "e.g. OS — Overall Survival",
                            "Time-to-event (required)", "0 = event, 1 = censored (required)",
                            "Event description"]}),
        "ADAE — Adverse Events (one row per event)": pd.DataFrame({
            "Variable": ["USUBJID", "AEDECOD", "AESOC", "AESEV", "AEREL", "AESER", "AESTDY/AEENDY"],
            "Type": ["text", "text", "text", "text", "text", "Y/N", "number"],
            "Description": ["Subject identifier (required)", "Preferred term (required)",
                            "System-organ class", "MILD / MODERATE / SEVERE",
                            "Causality vs treatment", "Serious AE flag", "Study day of onset/end"]}),
    }
    for title, spec in specs.items():
        with st.expander(f"**{title}**"):
            st.dataframe(spec, use_container_width=True, hide_index=True)
            ex_name = {"ADSL": "adsl", "ADVS": "advs", "ADTTE": "adtte", "ADAE": "adae"}[title.split(" ")[0]]
            st.download_button("⬇ Download template (CSV, first 5 example rows)",
                               pd.read_csv(EXAMPLE_DIR / f"{ex_name}.csv", nrows=5).to_csv(index=False).encode(),
                               f"{ex_name}_template.csv", "text/csv", key=f"tpl_{ex_name}")
    st.caption("The sidebar example studies were simulated for this app (no real patients) and are "
               "realistic in size and structure: STAT-2024-01 hypertension — ADSL 180 subjects, ADVS ≈ 4,300 "
               "rows, ADTTE 180, ADAE ≈ 350; ONC-2025-02 oncology — ADSL/ADTTE 150 subjects, ADAE ≈ 300, "
               "true median PFS 7.5 vs 11.5 months (HR ≈ 0.65).")
