"""Read and write trips as Parquet files."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from .schema import TELEMETRY_SCHEMA, TRIP_SCHEMA


def _table(df: pd.DataFrame, schema: pa.Schema) -> pa.Table:
    missing = [n for n in schema.names if n not in df.columns]
    if missing:
        raise ValueError(f"missing columns: {missing}")
    return pa.Table.from_pandas(df[schema.names], schema=schema, preserve_index=False)


def write_telemetry(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(_table(df, TELEMETRY_SCHEMA), path, compression="zstd")
    return path


def write_trips(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(_table(df, TRIP_SCHEMA), path, compression="zstd")
    return path


def read_telemetry(path: str | Path, trip_ids=None, columns=None) -> pd.DataFrame:
    """Read one Parquet file or a whole folder of them."""
    dataset = ds.dataset(str(path), format="parquet", schema=TELEMETRY_SCHEMA)
    flt = ds.field("trip_id").isin(list(trip_ids)) if trip_ids is not None else None
    return dataset.to_table(columns=columns, filter=flt).to_pandas()


def telemetry_files(path: str | Path) -> list[Path]:
    path = Path(path)
    return [path] if path.is_file() else sorted(path.rglob("*.parquet"))


def read_trips(path: str | Path) -> pd.DataFrame:
    return pq.read_table(path, schema=TRIP_SCHEMA).to_pandas()
