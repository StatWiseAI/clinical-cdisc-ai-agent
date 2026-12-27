# ============================================================
# analysis.py — CDISC-style statistical analyses for the agent
# Auto-routes by dataset type; returns charts + honest stats.
# ============================================================
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


class AnalysisError(ValueError):
    pass


def detect_type(df: pd.DataFrame) -> str:
    cols = {str(c).upper() for c in df.columns}
    if "AEDECOD" in cols or "AESOC" in cols:
        return "AE"
    if {"USUBJID", "AVAL", "CNSR"} <= cols and "PARAMCD" in cols:
        return "TTE"
    if {"USUBJID", "PARAMCD", "AVAL", "AVISIT"} <= cols:
        return "BDS"
    if {"USUBJID", "AGE", "ARM"} <= cols or ("USUBJID" in cols and "TRT01A" in cols):
        return "ADSL"
    return "GENERIC"


def _se(s: pd.Series) -> float:
    s = s.dropna()
    return float(s.std(ddof=1) / np.sqrt(len(s))) if len(s) > 1 else np.nan


# ---------------- ADSL ----------------
def adsl_panel(df: pd.DataFrame) -> dict:
    by_arm = df.groupby("ARM")["USUBJID"].nunique().reset_index(name="Subjects")
    sex = df.groupby(["ARM", "SEX"])["USUBJID"].nunique().unstack(fill_value=0)
    age = df.groupby("ARM")["AGE"].agg(["mean", "std", "min", "max"]).round(1)
    if "EOSSTT" in df.columns:
        disc = df.groupby(["ARM", "EOSSTT"])["USUBJID"].nunique().unstack(fill_value=0)
        done_col = next((c for c in disc.columns if str(c).upper().startswith("COMPLETED")), None)
        totals = disc.sum(axis=1)
        compl = (disc[done_col] / totals * 100).round(1) if done_col and totals.sum() else pd.Series(np.nan, index=totals.index)
    else:
        disc = pd.DataFrame(index=df["ARM"].unique())
        compl = pd.Series(np.nan, index=df["ARM"].unique())
    anova_p = None
    groups = [g["AGE"].dropna() for _, g in df.groupby("ARM")] if "AGE" in df.columns else []
    if len(groups) > 1 and all(len(g) > 2 for g in groups):
        try:
            anova_p = float(stats.f_oneway(*groups).pvalue)
        except Exception:
            anova_p = None
    return {"by_arm": by_arm, "sex": sex, "age": age, "disposition": disc,
            "completion_pct": compl, "age_anova_p": anova_p, "bmi": df.get("BMI")}


# ---------------- BDS (continuous efficacy) ----------------
def bds_panel(df: pd.DataFrame) -> dict:
    params = df[["PARAMCD", "PARAM"]].drop_duplicates().sort_values("PARAMCD")
    paramcd = params.iloc[0]["PARAMCD"]
    sub = df[df["PARAMCD"] == paramcd].copy()
    agg = sub.groupby(["ARM", "AVISITN"])["AVAL"].agg(mean="mean", se=_se, n="size").reset_index()
    chg_last = sub[sub["AVISITN"] == sub["AVISITN"].max()].dropna(subset=["CHG"])
    arms = sorted(chg_last["ARM"].unique())
    ref = "Placebo" if "Placebo" in arms else arms[0]
    tests = []
    for arm in arms:
        if arm == ref:
            continue
        a = chg_last.loc[chg_last["ARM"] == arm, "CHG"].dropna()
        b = chg_last.loc[chg_last["ARM"] == ref, "CHG"].dropna()
        if len(a) > 2 and len(b) > 2:
            t = stats.ttest_ind(a, b, equal_var=False)
            tests.append({"arm": arm, "vs": ref, "mean_chg": a.mean(), "mean_ref": b.mean(),
                          "diff": a.mean() - b.mean(), "t": float(t.statistic), "p": float(t.pvalue),
                          "n": len(a), "n_ref": len(b)})
    compl = df.groupby("ARM")["USUBJID"].nunique()
    started = sub[sub["AVISITN"] == 0].groupby("ARM")["USUBJID"].nunique()
    last_v = sub["AVISITN"].max()
    retained = sub[sub["AVISITN"] == last_v].groupby("ARM")["USUBJID"].nunique()
    retention = (retained / started * 100).round(1)
    return {"params": params, "paramcd": paramcd, "profile": agg, "chg_last": chg_last,
            "tests": tests, "last_visit": sub.loc[sub["AVISITN"] == last_v, "AVISIT"].iloc[0],
            "retention": retention}


# ---------------- TTE ----------------
def km_curve(durations: np.ndarray, events: np.ndarray):
    t_sorted = np.sort(np.unique(durations))
    surv, ts, ss = 1.0, [0.0], [1.0]
    for t in t_sorted:
        at_risk = int((durations >= t).sum())
        deaths = int(((durations == t) & (events == 1)).sum())
        if at_risk > 0 and deaths > 0:
            surv *= 1 - deaths / at_risk
        ts.append(float(t)); ss.append(surv)
    return np.array(ts), np.array(ss)


def logrank(durations, events, groups) -> float:
    """Multivariate log-rank; returns the two-sided p-value (chi-square, k-1 df)."""
    durations = np.asarray(durations, float); events = np.asarray(events, int)
    groups = np.asarray(groups)
    gnames = pd.unique(groups); k = len(gnames)
    O = np.zeros(k); E = np.zeros(k); V = 0.0
    event_times = np.unique(durations[events == 1])
    for t in event_times:
        at_risk = groups.apply(lambda g: ((groups == g) & (durations >= t)).sum()) if isinstance(groups, pd.Series) else \
            np.array([((groups == g) & (durations >= t)).sum() for g in gnames])
        n = at_risk.sum()
        if n == 0:
            continue
        d_j = np.array([(((groups == g) & (durations == t) & (events == 1))).sum() for g in gnames])
        d = d_j.sum()
        if d == 0:
            continue
        O += d_j
        E += d * at_risk / n
        if n > 1:
            V += d * (n - d) / n * np.sum(at_risk / n * (1 - at_risk / n)) * n / (n - 1)
    stat = float(np.sum((O - E) ** 2) / V) if V > 0 else 0.0
    return float(1 - stats.chi2.cdf(stat, k - 1))


def tte_panel(df: pd.DataFrame) -> dict:
    def _km_median(g):
        vals = g.to_numpy()
        ts, ss = km_curve(vals, (np.ones_like(vals)).astype(int)) if vals.ndim == 1 else _km_surv(vals)
        if len(ss) == 0 or ss[-1] > 0.5:
            return np.nan  # curve never reaches 50% -> median not reached
        # ss is decreasing; reverse both so x is increasing for np.interp
        return float(np.interp(0.5, list(ss)[::-1], list(ts)[::-1]))

    med = df.groupby("ARM")["AVAL"].apply(_km_median)
    p = logrank(df["AVAL"].to_numpy(), (df["CNSR"] == 0).astype(int).to_numpy(), df["ARM"])
    curves = {}
    for arm, g in df.groupby("ARM"):
        ts, ss = km_curve(g["AVAL"].to_numpy(), (g["CNSR"] == 0).astype(int).to_numpy())
        curves[arm] = (ts, ss)
    events = df.groupby("ARM").apply(lambda g: f"{(g['CNSR'] == 0).sum()} ({(g['CNSR'] == 0).mean():.0%})")
    return {"curves": curves, "logrank_p": p, "events": events,
            "medians": df[df["CNSR"] == 0].groupby("ARM")["AVAL"].median() if False else med}


def _km_surv(vals):
    durs = vals[:, 0] if vals.ndim == 2 else vals
    ev = vals[:, 1] if vals.ndim == 2 else np.ones_like(durs)
    ts, ss = km_curve(durs, ev)
    return ts, ss


# ---------------- AE ----------------
def ae_panel(df: pd.DataFrame) -> dict:
    subj = df.groupby("ARM")["USUBJID"].nunique()
    total = df.groupby("ARM")["USUBJID"].nunique()  # subjects in arm (approx: subjects with AEs)
    inc = df.drop_duplicates(["USUBJID"]).groupby("ARM")["USUBJID"].nunique()
    soc = df.drop_duplicates(["USUBJID", "AESOC"]).groupby(["AESOC", "ARM"])["USUBJID"].nunique().unstack(fill_value=0)
    sev = df.drop_duplicates(["USUBJID", "AEDECOD"]).groupby(["AESEV", "ARM"])["USUBJID"].nunique().unstack(fill_value=0)
    top_pt = df.groupby(["ARM", "AEDECOD"])["USUBJID"].nunieque() if False else \
        df.drop_duplicates(["USUBJID", "AEDECOD"]).groupby(["ARM", "AEDECOD"])["USUBJID"].nunique().reset_index(name="n").sort_values("n", ascending=False)
    ser = df[df["AESER"] == "Y"]
    return {"incidence": inc, "soc": soc, "severity": sev, "top_pt": top_pt.head(10),
            "serious": ser, "all_subjects": subj}


# ---------------- generic ----------------
def generic_panel(df: pd.DataFrame) -> dict:
    num = df.select_dtypes("number").describe().T[["mean", "std", "min", "max"]].round(2)
    cat = {c: df[c].value_counts().head(6) for c in df.select_dtypes(include=["object"]).columns[:8]}
    miss = df.isna().mean().round(4) * 100
    return {"numeric": num, "categorical": cat, "missing": miss[miss > 0]}


def analysis_summary_text(kind: str, panel: dict) -> str:
    """Compact text summary of the computed results — fed to the AI agent."""
    if kind == "ADSL":
        return (f"Subjects by arm: {dict(panel['by_arm'].values.tolist())}. "
                f"Mean age by arm: {panel['age']['mean'].round(1).to_dict()}. "
                f"Completion % by arm: {panel['completion_pct'].to_dict()}. "
                f"Baseline age ANOVA p={panel['age_anova_p']:.3f}" if panel.get("age_anova_p") else
                f"Subjects by arm: {dict(panel['by_arm'].values.tolist())}.")
    if kind == "BDS":
        t = "; ".join(f"{r['arm']}: diff {r['diff']:+.1f} vs {r['vs']} (p={r['p']:.4f}, n={r['n']})"
                      for r in panel["tests"]) or "no between-arm tests available"
        return (f"Dataset type: BDS continuous efficacy ({panel['paramcd']}). "
                f"Last visit: {panel['last_visit']}. Change-from-baseline comparisons: {t}. "
                f"Retention % at last visit: {panel['retention'].to_dict()}.")
    if kind == "TTE":
        return (f"Dataset type: time-to-event. Log-rank p={panel['logrank_p']:.4f}. "
                f"Events by arm (n, %): {dict(panel['events'])}.")
    if kind == "AE":
        return (f"AE incidence (subjects with >=1 AE) by arm: {dict(panel['incidence'])}. "
                f"Most common preferred terms: {panel['top_pt'].head(5).to_dict('records')}. "
                f"Serious AEs: {len(panel['serious'])}.")
    return "Generic profile computed."


# ---------------- advanced tier (opt-in) ----------------
def adsl_advanced(df: pd.DataFrame) -> dict:
    """Pairwise Tukey, effect size, Kruskal-Wallis, chi-square disposition, Table 1."""
    out = {}
    groups = [g["AGE"].dropna() for _, g in df.groupby("ARM")]
    arms = sorted(df["ARM"].unique())
    if len(groups) > 1 and all(len(g) > 2 for g in groups):
        tk = stats.tukey_hsd(*groups)
        rows = []
        for i, a1 in enumerate(arms[:len(groups)]):
            for j in range(i + 1, len(groups)):
                if j < tk.pvalue.shape[0]:
                    rows.append({"comparison": f"{a1} vs {arms[j]}",
                                 "mean_diff": round(float(groups[j].mean() - groups[i].mean()), 2),
                                 "p_tukey": round(float(tk.pvalue[j, i] if j < tk.pvalue.shape[1] else tk.pvalue[i, j]), 4)})
        out["tukey"] = pd.DataFrame(rows)
        grand = df["AGE"].dropna()
        ss_between = sum(len(g) * (g.mean() - grand.mean()) ** 2 for g in groups)
        ss_total = ((grand - grand.mean()) ** 2).sum()
        out["eta_squared"] = round(float(ss_between / ss_total), 3) if ss_total else np.nan
        out["kruskal_p"] = round(float(stats.kruskal(*groups).pvalue), 4)
    if "EOSSTT" in df.columns:
        ct = pd.crosstab(df["ARM"], df["EOSSTT"].astype(str).str.upper().str.startswith("COMPLETED"))
        ct.columns = ["Discontinued", "Completed"] if False in ct.columns else ct.columns
        try:
            out["disposition_chi2_p"] = round(float(stats.chi2_contingency(ct)[1]), 4)
        except ValueError:
            out["disposition_chi2_p"] = None
    t1 = df.groupby("ARM").agg(**{
        "N": ("USUBJID", "nunique"), "Age mean (SD)": ("AGE", lambda s: f"{s.mean():.1f} ({s.std():.1f})")})
    if "SEX" in df.columns:
        t1["% Female"] = df.groupby("ARM").apply(lambda g: f"{(g['SEX'] == 'F').mean():.0%}")
    if "WEIGHT" in df.columns:
        t1["Weight mean (SD)"] = df.groupby("ARM")["WEIGHT"].apply(lambda s: f"{s.mean():.1f} ({s.std():.1f})")
    out["table1"] = t1.reset_index()
    return out


def bds_advanced(df: pd.DataFrame, paramcd: str) -> dict:
    """Mann-Whitney U + Holm correction on change from baseline at last visit."""
    sub = df[df["PARAMCD"] == paramcd]
    if "CHG" not in sub.columns or "AVISITN" not in sub.columns:
        return {}
    last = sub["AVISITN"].max()
    end = sub[sub["AVISITN"] == last].dropna(subset=["CHG"])
    arms = sorted(end["ARM"].unique())
    ref = end[end["ARM"] == arms[0]]["CHG"]
    raw = []
    for a in arms[1:]:
        other = end[end["ARM"] == a]["CHG"]
        if len(ref) > 2 and len(other) > 2:
            raw.append({"arm": a, "vs": arms[0], "p_mannwhitney": float(stats.mannwhitneyu(other, ref, alternative="two-sided").pvalue)})
    if raw:
        ps = np.array([r["p_mannwhitney"] for r in raw])
        order = np.argsort(ps)
        m = len(ps)
        adj = np.empty(m)
        running = 0.0
        for rank, idx in enumerate(order[::-1]):
            k = m - rank
            running = max(running, ps[idx] * m / k)
            adj[idx] = min(running, 1.0)
        for r, a in zip(raw, adj):
            r["p_holm"] = round(float(a), 4)
            r["p_mannwhitney"] = round(r["p_mannwhitney"], 4)
    return {"mw_tests": raw, "visit": last}


def tte_advanced(df: pd.DataFrame) -> dict:
    """Cox regression HR per arm vs reference (lifelines if available) + landmark survival."""
    out = {}
    try:
        from lifelines import CoxPHFitter
    except ImportError:
        out["cox_note"] = "Cox regression unavailable (lifelines not installed)."
        return out
    d = df[["AVAL", "CNSR", "ARM"]].copy()
    d["event"] = (d["CNSR"] == 0).astype(int)
    ref = sorted(d["ARM"].unique())[0]
    dd = pd.get_dummies(d, columns=["ARM"], drop_first=False)
    for c in dd.columns:
        if c.startswith("ARM_") and c == f"ARM_{ref}":
            dd = dd.drop(columns=[c])
    dd = dd.rename(columns={f"ARM_{a}": f"arm: {a}" for a in sorted(d['ARM'].unique())[1:]})
    try:
        cph = CoxPHFitter()
        cph.fit(dd[["AVAL", "event"] + [c for c in dd.columns if c.startswith("arm:")]],
                duration_col="AVAL", event_col="event")
        out["cox"] = cph.summary[["coef", "exp(coef)", "exp(coef) lower 95%", "exp(coef) upper 95%", "p"]].round(4)
        out["cox_note"] = f"Cox proportional hazards, reference arm: {ref}."
    except Exception as e:
        out["cox_note"] = f"Cox regression did not converge ({type(e).__name__})."
    for m in (12, 24):
        col = []
        for arm, g in d.groupby("ARM"):
            ev, dur = (g["event"].to_numpy(), g["AVAL"].to_numpy())
            ts, ss = km_curve(dur, ev)
            within = ts <= m
            col.append({"arm": arm, f"S({m}mo)": round(float(ss[np.argmax(within)] if within.any() else ss[-1]), 3)})
        out[f"landmark_{m}"] = pd.DataFrame(col)
    return out


def ae_advanced(df: pd.DataFrame) -> dict:
    """Fisher exact + relative risk for AE incidence per arm vs reference."""
    arms = sorted(df["ARM"].unique())
    allsub = df.groupby("ARM")["USUBJID"].nunique()
    withae = df.drop_duplicates("USUBJID").groupby("ARM")["USUBJID"].nunique()
    ref = arms[0]
    rows = []
    for a in arms[1:]:
        table = [[int(withae.get(a, 0)), int(allsub.get(a, 0) - withae.get(a, 0))],
                 [int(withae.get(ref, 0)), int(allsub.get(ref, 0) - withae.get(ref, 0))]]
        p = float(stats.fisher_exact(table)[1])
        r1 = withae.get(a, 0) / allsub.get(a, 1)
        r0 = withae.get(ref, 0) / allsub.get(ref, 1)
        rows.append({"arm": a, "vs": ref, "incidence": f"{r1:.0%} vs {r0:.0%}",
                     "rel_risk": round(r1 / r0, 2) if r0 else np.nan, "p_fisher": round(p, 4)})
    return {"fisher": rows, "ref": ref}
