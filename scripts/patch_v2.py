#!/usr/bin/env python3
"""One-shot patcher for the CDISC agent:
A. bullet-proof ADSL panel (disposition/completion/ANOVA)
B. app.py: per-chart error isolation, study-context selector, header context,
   AI context enrichment, Knowledge-Base admin SOP upload + starter-pack note
C. seed 4 placeholder SOPs into data/knowledge/
"""
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
ok, warn = [], []


def patch(path, old, new, tag):
    p = ROOT / path
    s = p.read_text(encoding="utf-8")
    if old not in s:
        warn.append(f"{tag}: target not found in {path}")
        return
    p.write_text(s.replace(old, new, 1), encoding="utf-8")
    ok.append(tag)


# ---------- A. analysis.py — ADSL robustness ----------
patch("src/analysis.py",
      '''    disc = df.groupby(["ARM", "EOSSTT"])["USUBJID"].nunique().unstack(fill_value=0)
    compl = (disc.get("COMPLETED", pd.Series(0, index=disc.index)) /
             disc.sum(axis=1) * 100).round(1)''',
      '''    if "EOSSTT" in df.columns:
        disc = df.groupby(["ARM", "EOSSTT"])["USUBJID"].nunique().unstack(fill_value=0)
        done_col = next((c for c in disc.columns if str(c).upper().startswith("COMPLETED")), None)
        totals = disc.sum(axis=1)
        compl = (disc[done_col] / totals * 100).round(1) if done_col and totals.sum() else pd.Series(np.nan, index=totals.index)
    else:
        disc = pd.DataFrame(index=df["ARM"].unique())
        compl = pd.Series(np.nan, index=df["ARM"].unique())''',
      "A1 disposition/completion")

patch("src/analysis.py",
      '''    groups = [g["AGE"].dropna() for _, g in df.groupby("ARM")]
    if len(groups) > 1 and all(len(g) > 2 for g in groups):
        anova_p = float(stats.f_oneway(*groups).pvalue)''',
      '''    groups = [g["AGE"].dropna() for _, g in df.groupby("ARM")] if "AGE" in df.columns else []
    if len(groups) > 1 and all(len(g) > 2 for g in groups):
        try:
            anova_p = float(stats.f_oneway(*groups).pvalue)
        except Exception:
            anova_p = None''',
      "A2 anova guard")

# ---------- B1. app.py — completion chart NaN/missing safe ----------
patch("app.py",
      '''                with c2:
                    fig2 = px.bar(panel["completion_pct"].reset_index(), x="ARM", y="EOSSTT",
                                  labels={"EOSSTT": "% completed"}, color_discrete_sequence=[ORANGE])
                    st.plotly_chart(style_fig(fig2, 320, legend=False), use_container_width=True)''',
      '''                with c2:
                    comp = panel.get("completion_pct")
                    if comp is None or comp.dropna().empty:
                        st.info("No disposition status (EOSSTT) in this dataset — completion rate n/a.")
                    else:
                        cc = comp.reset_index()
                        cc.columns = ["ARM", "pct"]
                        fig2 = px.bar(cc, x="ARM", y="pct", labels={"pct": "% completed"},
                                      color_discrete_sequence=[ORANGE])
                        st.plotly_chart(style_fig(fig2, 320, legend=False), use_container_width=True)''',
      "B1 completion chart")

# ---------- B2. app.py — ANOVA None-safe caption ----------
patch("app.py",
      '''                st.markdown("**Age by arm** — ANOVA across arms: " +
                            (f"p = {panel['age_anova_p']:.3f} (baseline comparability)" if panel["age_anova_p"] else "n/a"))''',
      '''                st.markdown("**Age by arm** — ANOVA across arms: " +
                            (f"p = {panel['age_anova_p']:.3f} (baseline comparability)"
                             if panel.get("age_anova_p") else "n/a"))''',
      "B2 anova caption")

# ---------- B3. app.py — study-context selector in sidebar ----------
patch("app.py",
      '''    st.divider()
    st.subheader("Knowledge base")''',
      '''    st.divider()
    st.subheader("Study context (optional)")
    phase = st.selectbox("Trial phase", ["auto / not specified", "Preclinical", "Phase I", "Phase II",
                                         "Phase III", "Phase IV", "Medical device study", "Observational"])
    indica = st.text_input("Indication / disease", placeholder="e.g. hypertension, oncology, rare disease…",
                           help="Descriptive only: shapes AI wording. The statistics adapt to your DATA, never to this setting.")
    st.session_state["study_phase"] = phase
    st.session_state["study_indication"] = indica.strip()
    st.divider()
    st.subheader("Knowledge base")''',
      "B3 study context")

# ---------- B4. app.py — header reflects context ----------
patch("app.py",
      '''st.caption("Explore ADaM-style datasets with automated statistical analyses, then interrogate "
           "them — and your own SOPs — with a grounded AI agent.")''',
      '''_ind = st.session_state.get("study_indication") or ""
_ph = st.session_state.get("study_phase") or ""
_has_ctx = bool(_ind) or (_ph and _ph != "auto / not specified")
st.caption(("Study context: " + _ind + (" — " + _ph if _ph and _ph != "auto / not specified" else "") + " — " if _has_ctx else "")
           + "Explore ADaM-style datasets with automated statistical analyses, then interrogate "
             "them — and your own SOPs — with a grounded AI agent. Works for any indication, phase "
             "or device study: the analyses adapt to your data, not to a fixed indication.")''',
      "B4 header")

# ---------- B5. app.py — AI context includes study note ----------
patch("app.py",
      '''    knowledge_index = st.session_state.knowledge_index
    if knowledge_index is None:
        knowledge_index = load_or_build_index(config)''',
      '''    _ph = st.session_state.get("study_phase") or ""
    _ind = st.session_state.get("study_indication") or ""
    study_note = ""
    if _ind or (_ph and _ph != "auto / not specified"):
        study_note = f"\\nSTUDY CONTEXT (user-provided, descriptive): phase={_ph or 'unspecified'}; indication={_ind or 'unspecified'}."
    knowledge_index = st.session_state.knowledge_index
    if knowledge_index is None:
        knowledge_index = load_or_build_index(config)''',
      "B5a study note")

patch("app.py",
      '''                answer = answer_question(config, prompt, st.session_state.messages[-8:], chunks,
                                         ("\\n\\n".join(ds_ctx) if ds_ctx else "No datasets loaded."))''',
      '''                answer = answer_question(config, prompt, st.session_state.messages[-8:], chunks,
                                         (("\\n\\n".join(ds_ctx) if ds_ctx else "No datasets loaded.") + study_note))''',
      "B5b answer call")

# ---------- B6. app.py — Knowledge Base tab: admin upload + starter pack ----------
DQ = '"' * 3
old_kb = '''    with c2:
        st.markdown("""<div class="sw-note"><b>How grounding works:</b> your documents are chunked and
        TF-IDF-indexed locally. For each question the agent retrieves the top passages and must cite them;
        if the knowledge base lacks the answer it says so instead of inventing. No document ever leaves this
        deployment — only the retrieved passages and your question go to the LLM.</div>""",
        unsafe_allow_html=True)'''
new_kb = '''    with c1:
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
        unsafe_allow_html=True)'''
patch("app.py", old_kb, new_kb, "B6 kb admin")

# ---------- C. seed placeholder SOPs ----------
kb = ROOT / "data" / "knowledge"
kb.mkdir(parents=True, exist_ok=True)
SOPS = {
    "SOP-BIOM-001_v1.0_SAP-preparation.md": """# SOP-BIOM-001 — Statistical Analysis Plan (SAP) Preparation (PLACEHOLDER)

**Status: PLACEHOLDER — replace with your controlled SOP via the Knowledge Base tab.**

## 1. Purpose
Define how statistical analysis plans are prepared, reviewed and version-controlled.

## 2. Minimum content of an SAP
- Study objectives and endpoints (primary / key secondary), estimands per ICH E9(R1)
- Analysis populations (ITT, Safety, Per-Protocol) with flags expected in ADSL
- Statistical methods per endpoint, incl. handling of missing data and multiplicity
- Tables/figures/listings (TLF) shells and numbering conventions

## 3. Workflow
Draft -> internal statistical review -> sponsor comment cycle -> final & signed before database lock.

## 4. References
ICH E9 Statistical Principles; ICH E9(R1) estimands addendum.
""",
    "SOP-CDISC-002_v1.0_ADaM-dataset-standards.md": """# SOP-CDISC-002 — ADaM Dataset Standards (PLACEHOLDER)

**Status: PLACEHOLDER — replace with your controlled SOP via the Knowledge Base tab.**

## 1. Dataset classes
- ADSL: one row per subject; key demographics, arms, population flags, disposition
- BDS: one row per subject per parameter per visit (AVAL, ABASE, CHG, AVISITN)
- ADTTE: time-to-event with AVAL, CNSR (0 = event, 1 = censored)
- OCCDS (e.g. ADAE): one row per event (AEDECOD, AESOC, severity, causality, serious flag)

## 2. Mandatory variable checks before release
USUBJID uniqueness; ARM/TRT01A consistency vs randomisation; CHG = AVAL - ABASE;
CNSR coding consistent with EVNTDESC; AE dates within the treatment window.

## 3. Metadata
Define-XML per the CDISC define.xml specification; dataset and variable labels mandatory.
""",
    "SOP-QC-003_v1.0_Independent-QC-and-review.md": """# SOP-QC-003 — Independent QC and Review (PLACEHOLDER)

**Status: PLACEHOLDER — replace with your controlled SOP via the Knowledge Base tab.**

## 1. Principle
Analyses powering decisions or regulatory submissions are independently QC'd: a second
programmer/statistician reproduces key outputs from source data, blind to the original code.

## 2. Scope in this app
The automated analyses (descriptives, t-tests, Kaplan-Meier, log-rank) are SUPPORTING outputs.
Before any regulatory use: reproduce with validated tooling, document QC, obtain sign-off.
AI-generated interpretations are never a QC substitute.

## 3. Documentation
QC log with dataset hash, program version, discrepancies and their resolution.
""",
    "SOP-DATA-004_v1.0_Data-handling-and-privacy.md": """# SOP-DATA-004 — Data Handling, Transfers & Privacy (PLACEHOLDER)

**Status: PLACEHOLDER — replace with your controlled SOP via the Knowledge Base tab.**

## 1. Principle
Clinical data are confidential. Upload only data you are authorised to process; prefer
anonymised extracts (coded USUBJIDs, no direct identifiers).

## 2. Handling in this app
Uploads stay on the deployment server; only aggregated summaries and computed statistics
are sent to the LLM provider when the AI is used. Raw rows are never sent. Delete uploads
after the engagement; record transfers in the study file.

## 3. Retention
Per sponsor agreement and applicable regulation (EU GDPR / HIPAA as applicable).
""",
}
for name, body in SOPS.items():
    (kb / name).write_text(body, encoding="utf-8")
ok.append("C1 seed SOPs (4 files)")

print("APPLIED:", len(ok))
for t in ok:
    print("  +", t)
if warn:
    print("WARNINGS:")
    for w in warn:
        print("  !", w)
    sys.exit(2)
print("PATCH_ALL_OK")
