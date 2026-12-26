# SOP-CDISC-002 — ADaM Dataset Standards (PLACEHOLDER)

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
