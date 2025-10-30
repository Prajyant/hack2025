import pandas as pd
from pathlib import Path


def load_telemetry_csv(path, chunk_size=1):
    """
    Generator that yields lap-by-lap telemetry data from a CSV
    path: string or Path to telemetry CSV file
    chunk_size: number of rows (timesteps) to yield at once
    Yields: dict for each lap/sample with relevant keys
    """
    df = pd.read_csv(path)
    n = len(df)
    for start in range(0, n, chunk_size):
        rows = df.iloc[start:start+chunk_size].to_dict(orient='records')
        if len(rows) == 1:
            yield rows[0]
        else:
            yield rows


def get_fields_in_csv(path):
    """
    Returns the list of columns in the CSV file for UI/config helpers
    """
    df = pd.read_csv(path, nrows=1)
    return list(df.columns)
