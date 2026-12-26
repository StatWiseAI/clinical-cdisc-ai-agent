from __future__ import annotations

from pathlib import Path
import pandas as pd
import pyreadstat

CANDIDATE_KEYS = [
    "USUBJID", "SUBJID", "STUDYID", "PARAM", "PARAMCD", "AVAL", "CNSR",
    "TRT01A", "TRT01P", "ARM", "ARMCD", "SAFFL", "ITTFL", "ASEQ", "ADT", "ADTM", "AVISIT"
]


def save_uploaded_file(uploaded_file, upload_dir: str) -> str:
    target_dir = Path(upload_dir)
    target_dir.mkdir(parents=True, exist_ok=True)
    target = target_dir / uploaded_file.name
    target.write_bytes(uploaded_file.getbuffer())
    return str(target)


def _load_table(path: str) -> pd.DataFrame:
    suffix = Path(path).suffix.lower()
    if suffix == ".xpt":
        df, _meta = pyreadstat.read_xport(path)
        return df
    if suffix == ".csv":
        return pd.read_csv(path)
    if suffix == ".xlsx":
        return pd.read_excel(path)
    if suffix == ".parquet":
        return pd.read_parquet(path)
    raise ValueError(f"Unsupported file type: {suffix}")


def load_table_any(path: str) -> pd.DataFrame:
    """Public loader for any supported clinical table format."""
    return _load_table(path)


def inspect_uploaded_dataset(path: str) -> dict:
    df = _load_table(path)
    columns = [str(c) for c in df.columns.tolist()]
    key_vars = [c for c in columns if c.upper() in CANDIDATE_KEYS]
    preview = df.head(8).fillna("")
    preview_markdown = preview.to_markdown(index=False)

    dtype_summary = {c: str(df[c].dtype) for c in df.columns[:50]}
    numeric_cols = df.select_dtypes(include=["number"]).columns.tolist()[:8]
    numeric_stats = {}
    for c in numeric_cols:
        s = df[c].dropna()
        if len(s):
            numeric_stats[c] = {
                "min": float(s.min()),
                "max": float(s.max()),
                "mean": float(s.mean()),
            }

    return {
        "file_name": Path(path).name,
        "path": path,
        "rows": int(df.shape[0]),
        "columns_count": int(df.shape[1]),
        "columns": columns,
        "candidate_key_vars": key_vars,
        "dtype_summary": dtype_summary,
        "numeric_stats": numeric_stats,
        "preview_markdown": preview_markdown,
    }


def summarize_dataset_for_prompt(dataset_context: list[dict]) -> str:
    if not dataset_context:
        return "No uploaded datasets are loaded in this session."
    parts = []
    for ds in dataset_context:
        parts.append(
            f"Dataset: {ds['file_name']}\n"
            f"Rows: {ds['rows']}, Columns: {ds['columns_count']}\n"
            f"Candidate key variables: {', '.join(ds['candidate_key_vars']) if ds['candidate_key_vars'] else 'None detected'}\n"
            f"Columns: {', '.join(ds['columns'][:80])}\n"
            f"Numeric stats: {ds['numeric_stats']}\n"
        )
    return "\n---\n".join(parts)
