# ============================================================
# synthetic_data.py — realistic example clinical datasets
# ------------------------------------------------------------
# Generates a coherent, deterministic Phase-II-style trial
# ("STAT-2024-01", hypothetical antihypertensive STAT-100):
#   ADSL  subject-level analysis dataset (1 row per subject)
#   ADVS  vital-signs BDS (multiple rows per subject/visit)
#   ADTTE time-to-event BDS (overall survival)
#   ADAE  adverse-event analysis dataset
# 180 subjects, 6 sites, 24 weeks, realistic effect sizes.
# All data are SIMULATED — no real patient information.
# ============================================================
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STUDYID = "STA-2024-01"
ARMS = ["Placebo", "STAT-100 Low Dose", "STAT-100 High Dose"]
AVISITS = [("Baseline", 0), ("Week 2", 2), ("Week 4", 4), ("Week 8", 8),
           ("Week 12", 12), ("Week 16", 16), ("Week 24", 24)]

RACES = ["White", "Black or African American", "Asian", "American Indian or Alaska Native"]
SOC_TERMS = {
    "Gastrointestinal disorders": ["Nausea", "Diarrhoea", "Dry mouth", "Abdominal pain"],
    "Nervous system disorders": ["Headache", "Dizziness", "Somnolence"],
    "Infections and infestations": ["Nasopharyngitis", "Urinary tract infection", "Influenza"],
    "Skin and subcutaneous tissue disorders": ["Rash", "Pruritus"],
    "Cardiac disorders": ["Palpitations", "Hypotension"],
}


def _subjects(rng) -> pd.DataFrame:
    n_per_arm = 60
    rows = []
    sid = 0
    for arm_i, arm in enumerate(ARMS):
        for _ in range(n_per_arm):
            sid += 1
            site = f"S{rng.integers(1, 7):02d}"
            sex = rng.choice(["M", "F"], p=[0.52, 0.48])
            age = int(np.clip(rng.normal(56, 13), 21, 85))
            race = rng.choice(RACES, p=[0.68, 0.16, 0.11, 0.05])
            # dropouts: slightly higher later in placebo (less perceived benefit)
            disc_week = {0: rng.choice([8, 12, 16], p=[0.4, 0.4, 0.2]) if rng.random() < 0.15 else None,
                         1: rng.choice([8, 12, 16, 24], p=[0.25, 0.25, 0.25, 0.25]) if rng.random() < 0.12 else None,
                         2: rng.choice([4, 8, 12], p=[0.3, 0.4, 0.3]) if rng.random() < 0.10 else None}[arm_i]
            completed = disc_week is None
            weight = float(np.clip(rng.normal(82, 14), 50, 130))
            rows.append({
                "STUDYID": STUDYID, "USUBJID": f"{STUDYID}-{sid:04d}",
                "SUBJID": f"{sid:04d}", "SITEID": site, "AGE": age,
                "AGEGR1": "18-40" if age < 41 else ("41-64" if age < 65 else "65+"),
                "SEX": sex, "RACE": race, "COUNTRY": "DEU",
                "ARM": arm, "TRT01P": arm, "TRT01A": arm,
                "RANDFL": "Y", "SAFFL": "Y", "ITTFL": "Y",
                "WEIGHT": round(weight, 1), "HEIGHT": round(float(np.clip(rng.normal(171, 10), 150, 200)), 1),
                "DISCONFL": "N" if completed else "Y",
                "DISCREAS": "" if completed else rng.choice(
                    ["Withdrawal by Subject", "Adverse Event", "Lost to Follow-up", "Physician Decision"],
                    p=[0.4, 0.3, 0.15, 0.15]),
                "EOSSTT": "COMPLETED" if completed else "DISCONTINUED",
                "TRTEDT_WEEK": 24 if completed else disc_week,
            })
    df = pd.DataFrame(rows)
    df["BMI"] = (df["WEIGHT"] / (df["HEIGHT"] / 100) ** 2).round(1)
    return df


def _advs(rng, adsl: pd.DataFrame) -> pd.DataFrame:
    params = {
        "SYSBP": ("Systolic Blood Pressure (mmHg)", 149, 11, {"Placebo": -1.0, "STAT-100 Low Dose": -6.5, "STAT-100 High Dose": -12.5}),
        "DIABP": ("Diastolic Blood Pressure (mmHg)", 93, 8, {"Placebo": -0.5, "STAT-100 Low Dose": -3.8, "STAT-100 High Dose": -7.2}),
        "HR": ("Heart Rate (bpm)", 74, 9, {"Placebo": 0.5, "STAT-100 Low Dose": 0.0, "STAT-100 High Dose": -1.5}),
        "WEIGHT": ("Weight (kg)", None, None, None),  # handled separately below
    }
    rows = []
    for _, s in adsl.iterrows():
        eff_week = int(s["TRTEDT_WEEK"])
        for paramcd, (param, base_mu, base_sd, effect) in params.items():
            if paramcd == "WEIGHT":
                continue
            base = float(np.clip(rng.normal(base_mu, base_sd), base_mu - 4 * base_sd, base_mu + 4 * base_sd))
            for visit, wk in AVISITS:
                if wk > eff_week:
                    continue  # discontinued subjects have no visits after withdrawal
                noise = rng.normal(0, base_sd * 0.55)
                if wk == 0:
                    aval = round(base + noise * 0.3, 1)
                else:
                    # placebo mostly noise; drug builds up then plateaus
                    frac = min(1.0, wk / 12)
                    aval = round(base + effect[s['ARM']] * frac + noise, 1)
                rows.append({
                    "STUDYID": s["STUDYID"], "USUBJID": s["USUBJID"], "ARM": s["ARM"],
                    "PARAMCD": paramcd, "PARAM": param, "AVISITN": wk, "AVISIT": visit,
                    "AVAL": aval, "ABASE": round(base, 1), "CHG": round(aval - base, 1),
                    "ANRLO": 90 if paramcd == "SYSBP" else (50 if paramcd == "DIABP" else 40 if paramcd == "HR" else np.nan),
                    "ANRHI": 130 if paramcd == "SYSBP" else (80 if paramcd == "DIABP" else 100 if paramcd == "HR" else np.nan),
                    "AVALU": "mmHg" if paramcd in ("SYSBP", "DIABP") else "bpm",
                })
    out = pd.DataFrame(rows)
    # weight trajectory: mild loss in active arms
    wrows = []
    for _, s in adsl.iterrows():
        eff_week = int(s["TRTEDT_WEEK"])
        base = s["WEIGHT"]
        eff = {"Placebo": 0.0, "STAT-100 Low Dose": -1.2, "STAT-100 High Dose": -2.8}[s["ARM"]]
        for visit, wk in AVISITS:
            if wk > eff_week:
                continue
            aval = round(base + (eff * min(1.0, wk / 16) if wk else 0) + rng.normal(0, 0.6), 1)
            wrows.append({"STUDYID": s["STUDYID"], "USUBJID": s["USUBJID"], "ARM": s["ARM"],
                          "PARAMCD": "WEIGHT", "PARAM": "Weight (kg)", "AVISITN": wk,
                          "AVISIT": visit, "AVAL": aval, "ABASE": base,
                          "CHG": round(aval - base, 1), "ANRLO": np.nan, "ANRHI": np.nan, "AVALU": "kg"})
    return pd.concat([out, pd.DataFrame(wrows)], ignore_index=True)


def _adtte(rng, adsl: pd.DataFrame) -> pd.DataFrame:
    # overall survival (months) — exponential, improvement by arm; ~28% events
    med = {"Placebo": 14.0, "STAT-100 Low Dose": 19.5, "STAT-100 High Dose": 26.0}
    rows = []
    for _, s in adsl.iterrows():
        lam = np.log(2) / med[s["ARM"]]
        t = float(rng.exponential(1 / lam))
        event = rng.random() < 0.30
        if not event:
            t = min(t, float(rng.uniform(2, 24)))  # administrative censoring
        rows.append({
            "STUDYID": s["STUDYID"], "USUBJID": s["USUBJID"], "ARM": s["ARM"],
            "PARAMCD": "OS", "PARAM": "Overall Survival (months)",
            "AVAL": round(min(t, 24.0), 2), "CNSR": 0 if event else 1,
            "EVNTDESC": "Death" if event else "Censored",
            "AVALU": "MONTHS",
        })
    return pd.DataFrame(rows)


def _adae(rng, adsl: pd.DataFrame) -> pd.DataFrame:
    prob_any = {"Placebo": 0.42, "STAT-100 Low Dose": 0.52, "STAT-100 High Dose": 0.63}
    rel_p = {"Placebo": 0.12, "STAT-100 Low Dose": 0.28, "STAT-100 High Dose": 0.45}
    rows = []
    for _, s in adsl.iterrows():
        n_ae = 0
        if rng.random() < prob_any[s["ARM"]]:
            n_ae = int(rng.choice([1, 2, 3], p=[0.65, 0.25, 0.10]))
        for _ in range(n_ae):
            soc = rng.choice(list(SOC_TERMS))
            pt = rng.choice(SOC_TERMS[soc])
            start_dy = int(rng.integers(2, 140))
            ser = bool(rng.random() < 0.03)
            rows.append({
                "STUDYID": s["STUDYID"], "USUBJID": s["USUBJID"], "ARM": s["ARM"],
                "AEDECOD": pt, "AESOC": soc,
                "AESEV": rng.choice(["MILD", "MODERATE", "SEVERE"], p=[0.58, 0.33, 0.09]),
                "AEREL": rng.choice(["NOT RELATED", "UNLIKELY RELATED", "POSSIBLY RELATED", "PROBABLY RELATED"],
                                    p=[0.60 - rel_p[s["ARM"]] / 2, 0.30 - rel_p[s["ARM"]] / 2,
                                       0.10, rel_p[s["ARM"]]]),
                "AESER": "Y" if ser else "N",
                "AEOUT": rng.choice(["RECOVERED", "RECOVERING", "NOT RECOVERED"], p=[0.7, 0.22, 0.08]),
                "AESTDY": start_dy, "AEENDY": start_dy + int(rng.integers(3, 21)),
                "TRTEMFL": "Y",
            })
    return pd.DataFrame(rows)


def generate_all(data_dir: str | Path, seed: int = 42) -> dict[str, pd.DataFrame]:
    """Generate (deterministically) and persist the four example datasets."""
    rng = np.random.default_rng(seed)
    adsl = _subjects(rng)
    advs = _advs(rng, adsl)
    adtte = _adtte(rng, adsl)
    adae = _adae(rng, adsl)
    out = {"adsl": adsl, "advs": advs, "adtte": adtte, "adae": adae}
    base = Path(data_dir)
    base.mkdir(parents=True, exist_ok=True)
    for name, df in out.items():
        df.to_csv(base / f"{name}.csv", index=False)
    return out


if __name__ == "__main__":
    d = generate_all(Path(__file__).resolve().parent.parent / "data" / "example")
    for k, v in d.items():
        print(f"{k}: {v.shape[0]:,} rows x {v.shape[1]} cols")
