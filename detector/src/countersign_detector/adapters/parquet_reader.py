"""The RowReader over Parquet. pyarrow is in the optional `train` group, so it is imported
only when a file is read."""

from pathlib import Path
from typing import Any


class ParquetReader:
    def read(self, path: Path) -> list[dict[str, Any]]:
        import pyarrow.parquet

        rows: list[dict[str, Any]] = pyarrow.parquet.read_table(path).to_pylist()
        return rows
