from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class FeatureSpec:
    """Feature specification (đặc tả biến) cho pipeline."""

    id_columns: tuple[str, ...] = ("RowNumber", "CustomerId", "Surname")
    target_column: str = "Exited"
    categorical_columns: tuple[str, ...] = ("Geography", "Gender")
    numeric_columns: tuple[str, ...] = (
        "CreditScore",
        "Age",
        "Tenure",
        "Balance",
        "NumOfProducts",
        "HasCrCard",
        "IsActiveMember",
        "EstimatedSalary",
    )


