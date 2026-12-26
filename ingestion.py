from io import BytesIO
from pathlib import Path
import numpy as np
import pandas as pd

MAX_ROWS = 100_000
MAX_COLUMNS = 100
MAX_BYTES = 20 * 1024 * 1024

def load_dataset(data: bytes, filename: str) -> pd.DataFrame:
    """Read a bounded dataset without persisting uploads."""
    if not data or len(data) > MAX_BYTES:
        raise ValueError("Upload must contain data and be at most 20 MB.")
    suffix = Path(filename).suffix.lower()
    if suffix == '.csv':
        df = pd.read_csv(BytesIO(data), nrows=MAX_ROWS + 1)
    elif suffix in {'.xlsx', '.xls'}:
        df = pd.read_excel(BytesIO(data), nrows=MAX_ROWS + 1)
    else:
        raise ValueError("Unsupported file format.")
    if df.empty or len(df) > MAX_ROWS or len(df.columns) > MAX_COLUMNS:
        raise ValueError("Dataset must have 1–100,000 rows and at most 100 columns.")
    df.columns = df.columns.map(str)
    if not df.columns.is_unique:
        raise ValueError("Column names must be unique.")
    return df.replace([np.inf, -np.inf], np.nan)
