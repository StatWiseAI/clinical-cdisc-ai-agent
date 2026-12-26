# ============================================================
# synthetic_onc.py — second example study: oncology survival
# ------------------------------------------------------------
# Generates a coherent, deterministic Phase-II-style oncology
# trial ("ONC-2025-02", hypothetical ONC-220 in advanced solid
# tumours):   ADSL  subject-level (150 subjects, 2 arms)
#             ADTTE progression-free survival (TTE, months)
#             ADAE  adverse events
# Design: 1:1 randomisation, SoC control vs ONC-220 + SoC,
# true median PFS 7.0 vs 12.5 months (HR ≈ 0.56), 24-month
# administrative censoring, ~8% random dropout censoring.
# All data are SIMULATED — no real patient information.
# ============================================================
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STUDYID = "ONC-2025-02"
ARMS = ["SoC (control)", "ONC-220 + SoC"]
MEDIANS = {0: 7.0, 1: 12.5}  # months, true exponential medians per arm
ADMIN_CENSOR = 24.0
RACES = ["White", "Black or African American", "Asian", "Other"]
SOC_TERMS = {
    "Gastrointestinal disorders": ["Nausea", "Diarrhoea", "Vomiting", "Stomatitis"],
    "Blood and lymphatic system disorders": ["Anaemia", "Neutropenia", "Thrombocytopenia"],
    "General disorders": ["Fatigue", "Asthenia", "Oedema peripheral"],
    "Nervous system disorders": ["Peripheral sensory neuropathy", "Headache", "Dysgeusia"],
    "Infections and infestations": ["Febrile neutropenia", "Pneumonia", "Nasopharyngitis"],
    "Metabolism and nutrition disorders": ["Decreased appetite", "Hypomagnesaemia"],
    "Respiratory, thoracic and mediastinal disorders": ["Dyspnoea", "Cough", "Epistaxis"],
}


def generate_all(outdir: Path) -> None:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(220505)

    adsl_rows, adtte_rows, adae_rows = [], [], []
    sid = 0
    ae_id = 0
    n_per_arm = 100

    for arm_i, arm in enumerate(ARMS):
        for _ in range(n_per_arm):
            sid += 1
            usubjid = f"{STUDYID}-{sid:04d}"
            site = f"S{rng.integers(1, 9):02d}"
            sex = rng.choice(["M", "F"], p=[0.55, 0.45])
            age = int(np.clip(rng.normal(62, 11), 27, 84))
            race = rng.choice(RACES, p=[0.70, 0.17, 0.09, 0.04])
            ecog = int(rng.choice([0, 1, 2], p=[0.45, 0.45, 0.10]))
            weight = round(float(np.clip(rng.normal(76, 13), 42, 125)), 1)

            # ---- PFS time-to-event -------------------------------------------
            true_med = MEDIANS[arm_i]
            event_time = float(rng.exponential(true_med / np.log(2)))
            drop = rng.random() < 0.08
            drop_t = float(rng.uniform(1.0, 18.0)) if drop else np.inf
            cens_t = min(ADMIN_CENSOR, drop_t)
            if event_time <= cens_t:
                aval, cnsr = round(event_time, 2), 0
                evnt = "Progressive disease" if rng.random() < 0.78 else "Death"
            else:
                aval, cnsr = round(cens_t, 2), 1
                evnt = ("Censored — administrative cutoff" if cens_t >= ADMIN_CENSOR
                        else "Censored — withdrawn lost to follow-up")

            # ---- ADSL (one row per subject) ----------------------------------
            if cnsr == 0 and evnt == "Progressive disease":
                eosstt, reason = "DISCONTINUED", "Progressive disease"
            elif cnsr == 0 and evnt == "Death":
                eosstt, reason = "DISCONTINUED", "Death"
            elif drop:
                eosstt, reason = "DISCONTINUED", "Withdrawal by subject"
            elif rng.random() < 0.06:
                eosstt, reason = "DISCONTINUED", "Adverse event"
            else:
                eosstt, reason = "COMPLETED", ""
            # derived: best response consistent with the event
            resp = "PROGRESSION DISEASE" if evnt == "Progressive disease" else \
                   rng.choice(["COMPLETE RESPONSE", "PARTIAL RESPONSE", "STABLE DISEASE"],
                              p=[0.10, 0.40, 0.50])
            adsl_rows.append({
                "STUDYID": STUDYID, "USUBJID": usubjid, "SUBJID": f"{sid:04d}",
                "SITEID": site, "AGE": age,
                "AGEGR1": "18-40" if age < 41 else ("41-64" if age < 65 else "65+"),
                "SEX": sex, "RACE": race, "COUNTRY": "DEU",
                "ARM": arm, "TRT01P": arm, "TRT01A": arm,
                "RANDFL": "Y", "SAFFL": "Y", "ITTFL": "Y",
                "ECOGGR1": f"ECOG {ecog}", "WEIGHT": weight,
                "EOSSTT": eosstt, "DISCREAS": reason,
                "BMIFL": "Y" if resp != "PROGRESSION DISEASE" else "N",
            })

            # ---- ADTTE (one row per subject) ----------------------------------
            adtte_rows.append({
                "STUDYID": STUDYID, "USUBJID": usubjid,
                "PARAMCD": "PFS", "PARAM": "Progression-Free Survival (months)",
                "AVAL": aval, "AVALU": "MONTHS", "CNSR": cnsr, "EVNTDESC": evnt,
                "ARM": arm, "AGE": age, "SEX": sex,
            })

            # ---- ADAE (0-5 events per subject, treatment-typical profile) -----
            ae_lambda = 2.4 if arm_i == 1 else 1.6
            n_ae = int(rng.poisson(ae_lambda))
            socs = list(SOC_TERMS.keys())
            for _ in range(n_ae):
                ae_id += 1
                # treatment arm gets more haematology/GI/GD events
                if arm_i == 1 and rng.random() < 0.35:
                    soc = rng.choice(socs[:3])
                else:
                    soc = rng.choice(socs)
                pt = str(rng.choice(SOC_TERMS[soc]))
                sev = str(rng.choice(["MILD", "MODERATE", "SEVERE"], p=[0.55, 0.35, 0.10]))
                rel = str(rng.choice(["RELATED", "NOT RELATED"], p=[0.6, 0.4])) if arm_i == 1 else \
                      str(rng.choice(["RELATED", "NOT RELATED"], p=[0.35, 0.65]))
                ser = "Y" if rng.random() < 0.04 else "N"
                adae_rows.append({
                    "STUDYID": STUDYID, "USUBJID": usubjid, "AETERM": pt.title(),
                    "AEDECOD": pt.title(), "AESOC": soc, "AESEV": sev,
                    "AEREL": rel, "AESER": ser,
                    "AESTDY": int(rng.integers(1, 160)), "AEENDY": int(rng.integers(2, 168)),
                    "ARM": arm,
                })

    rng.shuffle(adae_rows)
    adsl, adtte, adae = (pd.DataFrame(adsl_rows).sort_values("USUBJID"),
                         pd.DataFrame(adtte_rows).sort_values("USUBJID"),
                         pd.DataFrame(adae_rows))
    adsl.to_csv(outdir / "adsl.csv", index=False)
    adtte.to_csv(outdir / "adtte.csv", index=False)
    adae.to_csv(outdir / "adae.csv", index=False)


if __name__ == "__main__":
    generate_all(Path(__file__).resolve().parents[1] / "data" / "example_onc")
    print("oncology example study generated")
