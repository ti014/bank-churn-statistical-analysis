from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


@dataclass(frozen=True, slots=True)
class DatasetSpec:
    """Dataset specification (đặc tả dataset) để chuẩn hoá đường dẫn & schema."""

    csv_path: Path
    target_column: str = "Exited"


def load_churn_dataset(dataset_spec: DatasetSpec) -> pd.DataFrame:
    """Load dataset từ CSV.

    Lưu ý: hàm này chỉ đọc dữ liệu; làm sạch/tiền xử lý đặt ở module khác.
    """
    if not dataset_spec.csv_path.exists():
        raise FileNotFoundError(f"CSV not found: {dataset_spec.csv_path}")
    return pd.read_csv(dataset_spec.csv_path)


