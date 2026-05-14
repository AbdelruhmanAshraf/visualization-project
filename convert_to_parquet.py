"""
========================================================================
 CSV → Parquet Conversion Script for US Accidents Dataset
========================================================================
 PURPOSE:
   Convert the large (2.8 GB) US_Accidents_March23.csv into an optimized
   Apache Parquet file (~300–500 MB) for dramatically faster I/O.

 WHY PARQUET?
   • Columnar storage → only reads columns you actually need
   • Built-in Snappy compression → 5–10× smaller than CSV
   • Preserves data types → no re-parsing dates/categories on every load
   • Native pandas/PyArrow integration → zero extra code at read time

 USAGE:
   python3 convert_to_parquet.py

 OUTPUT:
   data/us_accidents.parquet
========================================================================
"""

import os
import sys
import time
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

# ── Configuration ──────────────────────────────────────────────────────
BASE_DIR = Path(__file__).resolve().parent
CSV_PATH = BASE_DIR / "US_Accidents_March23.csv"
OUTPUT_DIR = BASE_DIR / "data"
OUTPUT_PATH = OUTPUT_DIR / "us_accidents.parquet"

CHUNK_SIZE = 500_000  # rows per chunk – keeps RAM usage under ~2 GB

# Only keep the columns we actually need for the dashboard.
# This alone cuts 46 columns → 16, saving ~65% memory.
SELECTED_COLUMNS = [
    "Start_Time",
    "State",
    "Severity",
    "Distance(mi)",
    "Temperature(F)",
    "Weather_Condition",
    "Visibility(mi)",
    "City",
    "County",
    "Humidity(%)",
    "Pressure(in)",
    "Wind_Speed(mph)",
    "Sunrise_Sunset",
    "Start_Lat",
    "Start_Lng",
    "Timezone",
]

# Optimal dtypes for memory efficiency
DTYPE_MAP = {
    "State": "category",
    "City": "str",
    "County": "str",
    "Weather_Condition": "str",
    "Sunrise_Sunset": "category",
    "Timezone": "category",
    "Severity": "int8",
}


def convert():
    """Read CSV in chunks, optimize dtypes, and write a single Parquet file."""
    if not CSV_PATH.exists():
        print(f"❌ CSV not found: {CSV_PATH}")
        sys.exit(1)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("━" * 60)
    print("  CSV → Parquet Conversion")
    print("━" * 60)
    print(f"  Source : {CSV_PATH}")
    print(f"  Output : {OUTPUT_PATH}")
    print(f"  Chunk  : {CHUNK_SIZE:,} rows")
    print("━" * 60)

    start = time.time()
    writer = None
    total_rows = 0

    try:
        reader = pd.read_csv(
            CSV_PATH,
            usecols=SELECTED_COLUMNS,
            dtype={k: v for k, v in DTYPE_MAP.items() if k in SELECTED_COLUMNS},
            chunksize=CHUNK_SIZE,
        )

        for i, chunk in enumerate(reader):
            # ── Type Optimization ──────────────────────────────────
            # Convert time
            chunk["Start_Time"] = pd.to_datetime(
                chunk["Start_Time"], errors="coerce"
            )

            # Downcast floats from float64 → float32 (halves memory)
            float_cols = chunk.select_dtypes(include=["float64"]).columns
            for col in float_cols:
                chunk[col] = chunk[col].astype("float32")

            # Ensure severity is int8
            chunk["Severity"] = (
                pd.to_numeric(chunk["Severity"], errors="coerce")
                .fillna(2)
                .astype("int8")
            )

            # Convert categoricals
            for col in ["Weather_Condition", "City", "County"]:
                if col in chunk.columns:
                    chunk[col] = chunk[col].astype("category")

            # ── Write to Parquet ───────────────────────────────────
            table = pa.Table.from_pandas(chunk, preserve_index=False)

            if writer is None:
                writer = pq.ParquetWriter(
                    OUTPUT_PATH,
                    table.schema,
                    compression="snappy",
                )

            writer.write_table(table)
            total_rows += len(chunk)

            elapsed = time.time() - start
            rate = total_rows / elapsed if elapsed > 0 else 0
            print(
                f"  ✓ Chunk {i + 1:>3} │ "
                f"{total_rows:>10,} rows │ "
                f"{elapsed:>6.1f}s │ "
                f"{rate:>10,.0f} rows/s"
            )

    finally:
        if writer:
            writer.close()

    # ── Summary ────────────────────────────────────────────────────
    elapsed = time.time() - start
    csv_size = CSV_PATH.stat().st_size / (1024**2)
    pq_size = OUTPUT_PATH.stat().st_size / (1024**2)
    ratio = csv_size / pq_size if pq_size > 0 else 0

    print("━" * 60)
    print(f"  ✅ DONE in {elapsed:.1f}s")
    print(f"  Total rows  : {total_rows:,}")
    print(f"  CSV size     : {csv_size:,.0f} MB")
    print(f"  Parquet size : {pq_size:,.0f} MB")
    print(f"  Compression  : {ratio:.1f}× smaller")
    print("━" * 60)


if __name__ == "__main__":
    convert()
