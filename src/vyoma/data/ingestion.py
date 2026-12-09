"""Safe tabular ingestion: allowlisted extensions, confined paths, size/row limits, content sniffing.

Only CSV and Parquet are read. Archives are never extracted (no zip-bomb surface). Parquet needs
``pyarrow`` (optional dependency); if it is missing a clear error is raised.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from vyoma.core.errors import VyomaError
from vyoma.core.security import safe_join

ALLOWED_EXT = {".csv", ".parquet"}


def profile_frame(df: pd.DataFrame) -> dict[str, Any]:
    """Cheap data-quality profile: shape, dtypes, missingness, duplicates, numeric ranges."""
    num = df.select_dtypes("number")
    return {
        "rows": int(len(df)), "columns": list(map(str, df.columns)),
        "dtypes": {str(c): str(t) for c, t in df.dtypes.items()},
        "missing_fraction": {str(c): round(float(v), 4) for c, v in df.isna().mean().items() if v > 0},
        "duplicate_rows": int(df.duplicated().sum()),
        "numeric_ranges": {str(c): [float(num[c].min()), float(num[c].max())] for c in num.columns if num[c].notna().any()},
    }


def _sniff(path: Path, ext: str) -> None:
    with open(path, "rb") as fh:
        head = fh.read(8192)
    if ext == ".parquet":
        if not head.startswith(b"PAR1"):
            raise VyomaError("INVALID_SCHEMA", "file content is not Parquet")
    elif b"\x00" in head or head.startswith(b"PK\x03\x04"):
        raise VyomaError("INVALID_SCHEMA", "file content is not plain-text CSV")


def read_table(root: Path, relative: str, max_bytes: int = 50 * 1024 * 1024, max_rows: int = 500_000, chunk_rows: int = 50_000) -> pd.DataFrame:
    """Read ``root/relative`` safely. ``relative`` is a user-influenced name and is confined to ``root``."""
    path = safe_join(root, *Path(relative).parts)
    ext = path.suffix.lower()
    if ext not in ALLOWED_EXT:
        raise VyomaError("INVALID_SCHEMA", f"only {sorted(ALLOWED_EXT)} files are accepted")
    if not path.is_file():
        raise VyomaError("NOT_FOUND", "file not found")
    if path.stat().st_size > max_bytes:
        raise VyomaError("DATASET_TOO_LARGE", f"file exceeds {max_bytes} bytes")
    if path.stat().st_size == 0:
        raise VyomaError("INVALID_SCHEMA", "file is empty")
    _sniff(path, ext)
    try:
        if ext == ".parquet":
            try:
                df = pd.read_parquet(path)
            except ImportError as exc:
                raise VyomaError("INVALID_INPUT", "Parquet support needs the optional 'pyarrow' package") from exc
            if len(df) > max_rows:
                raise VyomaError("DATASET_TOO_LARGE", f"more than {max_rows} rows")
            return df
        parts, total = [], 0
        for chunk in pd.read_csv(path, chunksize=chunk_rows):
            total += len(chunk)
            if total > max_rows:
                raise VyomaError("DATASET_TOO_LARGE", f"more than {max_rows} rows")
            parts.append(chunk)
        if total == 0:
            raise VyomaError("INVALID_SCHEMA", "file has a header but no rows")
        return pd.concat(parts, ignore_index=True)
    except VyomaError:
        raise
    except (pd.errors.ParserError, pd.errors.EmptyDataError, UnicodeDecodeError, ValueError) as exc:
        raise VyomaError("INVALID_SCHEMA", "file could not be parsed as a table") from exc


def require_columns(df: pd.DataFrame, required: list[str], optional: list[str] | None = None) -> dict[str, Any]:
    """Schema drift check: missing columns are an error; extra columns are reported (never silently used)."""
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise VyomaError("INVALID_SCHEMA", "missing required columns", {"missing": missing})
    known = set(required) | set(optional or [])
    return {"extra_columns": [str(c) for c in df.columns if c not in known]}
